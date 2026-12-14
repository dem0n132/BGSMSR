# -*- coding: utf-8 -*-
"""BGSMSR: 本文提出的多模态序列推荐模型（论文版实现）。

模块对应关系（与论文 4.2 节一致）：
  * BTPC  4.2.1  时间门控的 ID 锚定相位校准（式 13-18）
  * BGAF  4.2.2  行为幅度摘要引导的模态频域滤波 + 残差门控
  * MCSA  4.2.3  固定记忆库协同频谱聚合（含频率共享复数滤波与软阈值）
  * 4.3          MoE 门控的个性化/协同双分支融合与残差式跨模态融合

实现要点：
  * 编码器特征离线预提取后冻结，训练不更新编码器参数；
  * 记忆库为固定容量 buffer，训练期写入、评估期只读，预测结果与批大小、
    样本顺序、batch 组成完全解耦；
  * 损失函数为 L = L_rec + lambda_deep * L_deep（标签平滑系数 0.1）。
"""

import math
import os

import torch
from torch import nn
from torch.nn import functional as F
from recbole.model.abstract_recommender import SequentialRecommender
from torch.utils.checkpoint import checkpoint


class GSAFilter(nn.Module):
    """协同频谱滤波器：频率共享的复数线性变换 + ReLU + 软阈值稀疏化。

    参数在所有频率上共享，仅沿通道维对谱成分做重组与稀疏化，不承担频率选择性。
    """

    def __init__(self, hidden_size, sparsity_threshold=0.02, scale=0.02, use_checkpoint=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.sparsity_threshold = sparsity_threshold
        self.use_checkpoint = use_checkpoint
        # 实部初始化为缩放的单位阵、虚部初始化为零，保证初始状态近似恒等变换
        self.r = nn.Parameter(scale * torch.eye(hidden_size))
        self.i = nn.Parameter(scale * torch.zeros(hidden_size, hidden_size))
        self.rb = nn.Parameter(scale * torch.zeros(hidden_size))
        self.ib = nn.Parameter(scale * torch.zeros(hidden_size))

    def _forward_core(self, z_fft):
        # 复数线性变换：(a+bi)(r+si) = (ac-bd) + (ad+bc)i
        o_real = F.relu(
            torch.einsum("bkfd,dd->bkfd", z_fft.real, self.r)
            - torch.einsum("bkfd,dd->bkfd", z_fft.imag, self.i)
            + self.rb
        )
        o_imag = F.relu(
            torch.einsum("bkfd,dd->bkfd", z_fft.imag, self.r)
            + torch.einsum("bkfd,dd->bkfd", z_fft.real, self.i)
            + self.ib
        )
        o_stack = torch.stack([o_real, o_imag], dim=-1)
        o_shrink = F.softshrink(o_stack, lambd=self.sparsity_threshold)
        return torch.view_as_complex(o_shrink)

    def forward(self, z_fft):
        if self.use_checkpoint and self.training:
            return checkpoint(self._forward_core, z_fft)
        return self._forward_core(z_fft)


class BGSMSR(SequentialRecommender):
    """BGSMSR 主模型。"""

    def __init__(self, config, dataset):
        super(BGSMSR, self).__init__(config, dataset)

        # ==================== 1. 基础配置与冻结特征 ====================
        self.data_name = config["dataset"].split("/")[-1]
        self.hidden_size = config["hidden_size"]
        self.max_seq_length = config["max_seq_length"]
        self.layer_norm_eps = config["layer_norm_eps"]
        self.initializer_range = config["initializer_range"]
        self.dropout_prob = config["hidden_dropout_prob"]

        # 预提取多模态特征所在目录，默认 ./dataset/<dataset>/
        self.emb_root = str(getattr(config, "emb_root", "./dataset"))

        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)

        emb_dir = os.path.join(self.emb_root, self.data_name)
        txt_emb = torch.load(os.path.join(emb_dir, "txt_emb.pt"), map_location="cpu")
        img_emb = torch.load(os.path.join(emb_dir, "img_emb.pt"), map_location="cpu")
        # 全局 z-score 标准化
        txt_emb = (txt_emb - txt_emb.mean(dim=0, keepdim=True)) / (
            txt_emb.std(dim=0, keepdim=True) + 1e-8
        )
        img_emb = (img_emb - img_emb.mean(dim=0, keepdim=True)) / (
            img_emb.std(dim=0, keepdim=True) + 1e-8
        )
        txt_emb = torch.nan_to_num(txt_emb, nan=0.0, posinf=1.0, neginf=-1.0)
        img_emb = torch.nan_to_num(img_emb, nan=0.0, posinf=1.0, neginf=-1.0)

        self.txt_embedding = nn.Embedding.from_pretrained(txt_emb, freeze=True)
        self.img_embedding = nn.Embedding.from_pretrained(img_emb, freeze=True)

        # 投影网络：两层 MLP + 层归一化
        self.txt_projection = nn.Sequential(
            nn.Linear(self.txt_embedding.embedding_dim, self.hidden_size * 2),
            nn.GELU(),
            nn.LayerNorm(self.hidden_size * 2, eps=self.layer_norm_eps),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
        )
        self.img_projection = nn.Sequential(
            nn.Linear(self.img_embedding.embedding_dim, self.hidden_size * 2),
            nn.GELU(),
            nn.LayerNorm(self.hidden_size * 2, eps=self.layer_norm_eps),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
        )
        self.proj_ln = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.dropout_prob)

        # 时域双向交叉注意力
        self.cross_attn_txt = nn.MultiheadAttention(
            embed_dim=self.hidden_size, num_heads=4,
            dropout=self.dropout_prob, batch_first=True,
        )
        self.cross_attn_img = nn.MultiheadAttention(
            embed_dim=self.hidden_size, num_heads=4,
            dropout=self.dropout_prob, batch_first=True,
        )
        self.txt_inject_gate = nn.Parameter(torch.tensor(-2.0))
        self.img_inject_gate = nn.Parameter(torch.tensor(-2.0))
        self.id_to_txt_gate = nn.Parameter(torch.tensor(-2.0))
        self.id_to_img_gate = nn.Parameter(torch.tensor(-2.0))

        # ==================== 2. 超参数 ====================
        self.topk_k = getattr(config, "cluster_topk", 32)
        self.freq_inter_scale = getattr(config, "freq_inter_scale", 0.1)
        self.modal_dropout_prob = getattr(config, "modal_dropout_prob", 0.1)
        self.use_gsa_checkpoint = getattr(config, "use_gsa_checkpoint", False)

        # MCSA 记忆库
        self.bank_capacity = int(getattr(config, "ibcsa_bank_capacity", 0))
        num_users = int(getattr(dataset, "user_num", 0) or getattr(self, "n_users", 0) or 0)
        if self.bank_capacity <= 0:
            self.bank_capacity = num_users
        if num_users > 0:
            self.bank_capacity = min(self.bank_capacity, num_users)
        self.bank_capacity = max(1, self.bank_capacity)
        self.bank_chunk = max(256, int(getattr(config, "ibcsa_bank_chunk", 4096)))
        self.bank_row_chunk = max(8, int(getattr(config, "ibcsa_bank_row_chunk", 64)))
        self.bank_gsa_pre_aggregate = bool(getattr(config, "ibcsa_gsa_pre_aggregate", False))
        # 指纹维度 = 3 模态 × (实部 d + 虚部 d)
        self.bank_fp_dim = self.hidden_size * 6
        self.register_buffer("bank_fp", torch.zeros(self.bank_capacity, self.bank_fp_dim))
        self.bank_sp_shape = (self.bank_capacity, self.max_seq_length // 2 + 1, self.hidden_size)
        for name in ("bank_sp_id", "bank_sp_txt", "bank_sp_img"):
            self.register_buffer(name, torch.zeros(*self.bank_sp_shape, dtype=torch.complex64))
        self.register_buffer("bank_owner", torch.full((self.bank_capacity,), -1, dtype=torch.long))
        self.register_buffer("bank_valid", torch.zeros(self.bank_capacity, dtype=torch.bool))

        # 损失与训练
        self.lambda_deep = getattr(config, "lambda_deep", 0.08)
        self.clip_norm = getattr(config, "clip_norm", 1.0)
        self.feat_clip = getattr(config, "feat_clip", 5.0)
        self.moe_temperature = getattr(config, "moe_temperature", 1.0)

        # BTPC（严格对应论文式 13-18）
        self.phase_time_clamp = getattr(config, "phase_time_clamp", 3.0)
        self.phase_calib_scale = getattr(config, "phase_calib_scale", 1.0)
        self.phase_residual_max = getattr(config, "phase_residual_max", math.pi / 2)
        self.phase_detach_theta = bool(getattr(config, "phase_detach_theta", True))
        self.phase_eps = getattr(config, "phase_eps", 1e-8)

        self.register_buffer("global_step", torch.tensor(0, dtype=torch.long))
        self.train_batch_size = config["train_batch_size"]
        self.steps_per_epoch = math.ceil(dataset.inter_num / self.train_batch_size)

        # ==================== 3. 频域网络层 ====================
        self.fft_len = self.max_seq_length // 2 + 1
        self.phase_residual_txt = nn.Parameter(torch.zeros(1, self.fft_len, 1))
        self.phase_residual_img = nn.Parameter(torch.zeros(1, self.fft_len, 1))

        # 式(13) MLP_time：两层全连接，隐藏层 ReLU，输出 1 维标量
        self.ti_apc_mlp = nn.Sequential(
            nn.Linear(self.max_seq_length, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(self.hidden_size // 2, 1),
        )

        # BGAF：行为幅度摘要 -> 模态特定滤波器 / 残差门控
        self.amp_signed_scale = getattr(config, "amp_signed_scale", 0.05)
        self.freq_amp_modulate = nn.Sequential(
            nn.Linear(9, self.hidden_size // 4),
            nn.GELU(),
            nn.Linear(self.hidden_size // 4, 3),
        )
        self.freq_phase_offset = nn.Sequential(
            nn.Linear(self.max_seq_length, self.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_size // 2, 2),
        )

        def _make_filter():
            return nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size // 2),
                nn.ReLU(),
                nn.Linear(self.hidden_size // 2, self.fft_len),
                nn.Sigmoid(),
            )

        self.filter_id = _make_filter()
        self.filter_txt = _make_filter()
        self.filter_img = _make_filter()

        self.res_gate = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_size // 2, 3),
            nn.Sigmoid(),
        )

        # ========== MCSA 协同频谱滤波 ==========
        self.gsa_sparsity_threshold = getattr(config, "gsa_sparsity_threshold", 0.02)
        self.gsa_scale = getattr(config, "gsa_scale", 0.02)
        self.gsa_id = GSAFilter(
            self.hidden_size, self.gsa_sparsity_threshold, self.gsa_scale, self.use_gsa_checkpoint
        )
        self.gsa_txt = GSAFilter(
            self.hidden_size, self.gsa_sparsity_threshold, self.gsa_scale, self.use_gsa_checkpoint
        )
        self.gsa_img = GSAFilter(
            self.hidden_size, self.gsa_sparsity_threshold, self.gsa_scale, self.use_gsa_checkpoint
        )

        # 同模态双分支 MoE 门控
        def _make_moe():
            return nn.Sequential(
                nn.Linear(self.hidden_size * 4, self.hidden_size // 2),
                nn.ReLU(),
                nn.Linear(self.hidden_size // 2, 2),
            )

        self.moe_id = _make_moe()
        self.moe_txt = _make_moe()
        self.moe_img = _make_moe()

        # ========== 残差式跨模态融合 ==========
        self.txt_alpha = nn.Parameter(torch.tensor(-1.7))
        self.img_alpha = nn.Parameter(torch.tensor(-1.7))
        self.txt_alpha_max = getattr(config, "txt_alpha_max", getattr(config, "max_modal_alpha", 0.3))
        self.img_alpha_max = getattr(config, "img_alpha_max", getattr(config, "max_modal_alpha", 0.3))
        self.modal_reliability_floor = getattr(config, "modal_reliability_floor", 0.2)
        self.modal_reliability_init = getattr(config, "modal_reliability_init", 4.0)
        self.modal_reliability_gate = nn.Sequential(
            nn.Linear(self.hidden_size * 5, self.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(getattr(config, "modal_reliability_dropout", self.dropout_prob)),
            nn.Linear(self.hidden_size // 2, 2),
        )

        self.freq_residual = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps),
            nn.GELU(),
        )
        self.final_ln = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)

        # ==================== 权重初始化 ====================
        self.apply(self._init_weights)
        nn.init.normal_(self.txt_projection[-1].weight, mean=0.0, std=0.01)
        nn.init.constant_(self.txt_projection[-1].bias, 0.0)
        nn.init.normal_(self.img_projection[-1].weight, mean=0.0, std=0.01)
        nn.init.constant_(self.img_projection[-1].bias, 0.0)
        nn.init.constant_(self.freq_amp_modulate[-1].weight, 0.0)
        nn.init.constant_(self.freq_amp_modulate[-1].bias, 0.0)
        nn.init.constant_(self.modal_reliability_gate[-1].weight, 0.0)
        nn.init.constant_(self.modal_reliability_gate[-1].bias, self.modal_reliability_init)
        nn.init.constant_(self.freq_phase_offset[-1].weight, 0.0)
        nn.init.constant_(self.freq_phase_offset[-1].bias, 0.0)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            if module.weight.requires_grad:
                module.weight.data.normal_(mean=0.0, std=self.initializer_range)
                module.weight.data = torch.clamp(
                    module.weight.data, -self.feat_clip, self.feat_clip
                )
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    # ==================== 时间信号 ====================
    def _generate_pseudo_timestamp(self, input_idx, seq_length):
        B, N = input_idx.shape
        pseudo_ts = torch.zeros(B, N, device=input_idx.device)
        for b in range(B):
            real_len = seq_length[b].item()
            pseudo_ts[b, :real_len] = torch.linspace(
                0, real_len - 1, real_len, device=input_idx.device
            )
        return pseudo_ts

    @staticmethod
    def _interaction_get(interaction, key, default=None):
        try:
            if key in interaction:
                return interaction[key]
        except TypeError:
            pass
        return getattr(interaction, key, default)

    def _get_timestamp(self, interaction):
        """读取序列级时间戳；缺失时由 _prepare_timestamp 回退为位置伪时间。"""
        candidates = ["timestamp_list", "time_list"]
        time_field = getattr(self, "TIME_FIELD", None)
        if time_field:
            candidates.append(f"{time_field}_list")
        for key in candidates:
            value = self._interaction_get(interaction, key, None)
            if value is not None:
                return value
        return None

    def _prepare_timestamp(self, input_idx, seq_length, timestamp, N):
        if timestamp is None:
            return self._generate_pseudo_timestamp(input_idx, seq_length).float()
        timestamp = timestamp.to(input_idx.device).float()
        if timestamp.size(1) < N:
            timestamp = F.pad(timestamp, (0, N - timestamp.size(1)), value=0.0)
        elif timestamp.size(1) > N:
            timestamp = timestamp[:, :N]
        return timestamp.float()

    def _build_phase_time_signal(self, timestamp, seq_mask):
        """构造标准化时间间隔信号 x~_u（式 13 的输入）。"""
        diff = torch.clamp(timestamp[:, 1:] - timestamp[:, :-1], min=0.0)
        raw_intervals = torch.zeros_like(timestamp, dtype=torch.float32, device=timestamp.device)
        # 只在相邻两个位置都有效时才构成时间间隔，避免填充位 0 参与差分
        pair_mask = seq_mask[:, 1:] * seq_mask[:, :-1]
        raw_intervals[:, 1:] = torch.log2(diff + 1.0) * pair_mask
        raw_intervals = raw_intervals * seq_mask

        valid_count = seq_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (raw_intervals * seq_mask).sum(dim=1, keepdim=True) / valid_count
        var = ((raw_intervals - mean) * seq_mask).pow(2).sum(dim=1, keepdim=True) / valid_count
        norm_intervals = (raw_intervals - mean) / torch.sqrt(var + self.phase_eps)
        norm_intervals = torch.clamp(
            norm_intervals, -self.phase_time_clamp, self.phase_time_clamp
        )
        norm_intervals = norm_intervals * seq_mask
        return norm_intervals, raw_intervals

    def _safe_complex_norm(self, complex_tensor):
        return torch.sqrt(complex_tensor.real ** 2 + complex_tensor.imag ** 2 + 1e-10)

    def _get_euler_fingerprint(self, z_feat):
        z_mean = z_feat.mean(dim=1)
        return torch.cat([z_mean.real, z_mean.imag], dim=-1)

    def _complex_dropout(self, z, p):
        """复数 Dropout：实虚部共用同一掩码，保持相位关系。"""
        if not self.training or p == 0:
            return z
        mask = torch.ones_like(z.real, device=z.device)
        mask = F.dropout(mask, p=p, training=True)
        return torch.complex(z.real * mask, z.imag * mask)

    # ==================== BTPC ====================
    def _time_gated_mvu_phase_calibrate(self, Z_id, Z_txt, Z_img, time_intervals):
        """BTPC：时间门控的 ID 锚定相位校准（式 13-18）。

        ID 频谱为锚点，文本/图像频谱沿抵消相位差的方向旋转；旋转强度由时间门控
        统一调节，并叠加频率级有界残差补偿系统偏差。校准只改变相位、不改变幅度。
        """
        B, F = Z_id.size(0), Z_id.size(1)

        # 式(13) g_u = sigmoid(MLP_time(x~_u))
        g_time = torch.sigmoid(self.ti_apc_mlp(time_intervals)).view(B, 1, 1)
        if self.phase_calib_scale != 1.0:
            g_time = self.phase_calib_scale * g_time

        # 式(14) C^m = Z^m ⊙ conj(Z^id)
        cross_txt = Z_txt * torch.conj(Z_id)
        cross_img = Z_img * torch.conj(Z_id)

        # 式(15) θ_f = arg(Σ_d C_f,d / |C_f,d|)：单位化后沿隐藏维圆周平均再取辐角
        unit_txt = cross_txt / self._safe_complex_norm(cross_txt)
        unit_img = cross_img / self._safe_complex_norm(cross_img)
        theta_txt = torch.atan2(
            unit_txt.imag.mean(dim=-1, keepdim=True),
            unit_txt.real.mean(dim=-1, keepdim=True) + self.phase_eps,
        )
        theta_img = torch.atan2(
            unit_img.imag.mean(dim=-1, keepdim=True),
            unit_img.real.mean(dim=-1, keepdim=True) + self.phase_eps,
        )
        if self.phase_detach_theta:
            # 仅切断相位估计的反传路径，前向数值与式(15) 完全一致
            theta_txt = theta_txt.detach()
            theta_img = theta_img.detach()

        # 式(16) r_f = r_max · tanh(a_f)，r_max = π/2
        residual_txt = self.phase_residual_max * torch.tanh(
            self.phase_residual_txt[:, :F, :]
        )
        residual_img = self.phase_residual_max * torch.tanh(
            self.phase_residual_img[:, :F, :]
        )

        # 式(17) Δφ = -g_u · (θ + r_f)
        angle_txt = -g_time * (theta_txt + residual_txt)
        angle_img = -g_time * (theta_img + residual_img)

        # 式(18) 单位复数旋转因子
        rot_txt = torch.complex(torch.cos(angle_txt), torch.sin(angle_txt))
        rot_img = torch.complex(torch.cos(angle_img), torch.sin(angle_img))
        Z_txt_calib = Z_txt * rot_txt
        Z_img_calib = Z_img * rot_img

        phase_stats = {
            "phase_gate": g_time.detach().mean(),
            "phase_theta_txt": theta_txt.detach().abs().mean(),
            "phase_theta_img": theta_img.detach().abs().mean(),
            "phase_shift_txt": angle_txt.detach().abs().mean(),
            "phase_shift_img": angle_img.detach().abs().mean(),
        }
        return Z_txt_calib, Z_img_calib, phase_stats

    # ==================== BGAF ====================
    def _freq_cross_modal_interact(self, Z_per_id, Z_per_txt, Z_per_img, time_intervals):
        """幅度互补调制 + 相位协同校准的频域跨模态交互。"""
        mag_id = self._safe_complex_norm(Z_per_id)
        mag_txt = self._safe_complex_norm(Z_per_txt)
        mag_img = self._safe_complex_norm(Z_per_img)
        phase_id = torch.angle(Z_per_id)
        phase_txt = torch.angle(Z_per_txt)
        phase_img = torch.angle(Z_per_img)

        id_energy = mag_id.mean(dim=-1, keepdim=True)
        txt_energy = mag_txt.mean(dim=-1, keepdim=True)
        img_energy = mag_img.mean(dim=-1, keepdim=True)
        txt_gap = (mag_txt - mag_id).abs().mean(dim=-1, keepdim=True)
        img_gap = (mag_img - mag_id).abs().mean(dim=-1, keepdim=True)
        txt_img_gap = (mag_txt - mag_img).abs().mean(dim=-1, keepdim=True)
        txt_ratio = txt_energy / (id_energy + 1e-8)
        img_ratio = img_energy / (id_energy + 1e-8)
        txt_img_ratio = txt_energy / (img_energy + 1e-8)
        amp_feat = torch.cat(
            [
                torch.log1p(id_energy),
                torch.log1p(txt_energy),
                torch.log1p(img_energy),
                torch.log1p(txt_gap),
                torch.log1p(img_gap),
                torch.log1p(txt_img_gap),
                torch.clamp(txt_ratio, 0.0, 5.0),
                torch.clamp(img_ratio, 0.0, 5.0),
                torch.clamp(txt_img_ratio, 0.0, 5.0),
            ],
            dim=-1,
        )
        amp_delta = self.amp_signed_scale * torch.tanh(self.freq_amp_modulate(amp_feat))
        delta_id = amp_delta[:, :, 0:1]
        delta_txt = amp_delta[:, :, 1:2]
        delta_img = amp_delta[:, :, 2:3]

        mag_id_enh = mag_id * (1.0 + delta_id)
        mag_txt_enh = mag_txt * (1.0 + delta_txt)
        mag_img_enh = mag_img * (1.0 + delta_img)

        phase_offset = self.freq_phase_offset(time_intervals)
        phase_txt_align = phase_txt + phase_offset[:, 0:1].unsqueeze(-1) * torch.sin(
            phase_id - phase_txt
        )
        phase_img_align = phase_img + phase_offset[:, 1:2].unsqueeze(-1) * torch.sin(
            phase_id - phase_img
        )

        Z_id_inter = torch.complex(
            mag_id_enh * torch.cos(phase_id), mag_id_enh * torch.sin(phase_id)
        )
        Z_txt_inter = torch.complex(
            mag_txt_enh * torch.cos(phase_txt_align), mag_txt_enh * torch.sin(phase_txt_align)
        )
        Z_img_inter = torch.complex(
            mag_img_enh * torch.cos(phase_img_align), mag_img_enh * torch.sin(phase_img_align)
        )

        Z_per_id = Z_per_id + self.freq_inter_scale * Z_id_inter
        Z_per_txt = Z_per_txt + self.freq_inter_scale * Z_txt_inter
        Z_per_img = Z_per_img + self.freq_inter_scale * Z_img_inter
        return Z_per_id, Z_per_txt, Z_per_img

    # ==================== MCSA ====================
    @torch.no_grad()
    def _bank_write(self, fp, z_id, z_txt, z_img, user_id):
        """把当前批次用户写入固定槽位（仅训练期调用），特征 detach 后存储。"""
        if user_id is None:
            return
        slots = torch.remainder(user_id.long(), self.bank_capacity)
        self.bank_fp.index_copy_(0, slots, fp.detach().float())
        self.bank_sp_id.index_copy_(0, slots, z_id.detach().to(self.bank_sp_id.dtype))
        self.bank_sp_txt.index_copy_(0, slots, z_txt.detach().to(self.bank_sp_txt.dtype))
        self.bank_sp_img.index_copy_(0, slots, z_img.detach().to(self.bank_sp_img.dtype))
        self.bank_owner.index_copy_(0, slots, user_id.detach().long())
        self.bank_valid.index_copy_(0, slots, torch.ones_like(slots, dtype=torch.bool))

    def _bank_retrieve(self, query_fp, user_id, k):
        """在固定记忆库中检索 Top-K 邻居，屏蔽空槽位与同一用户槽位。"""
        total = self.bank_capacity
        k = max(1, min(int(k), total))
        q = F.normalize(query_fp.detach().float(), p=2, dim=-1)

        top_val, top_idx = None, None
        for start in range(0, total, self.bank_chunk):
            end = min(start + self.bank_chunk, total)
            sim = torch.matmul(
                q, F.normalize(self.bank_fp[start:end].float(), p=2, dim=-1).transpose(0, 1)
            )
            sim = sim.masked_fill(~self.bank_valid[start:end].unsqueeze(0), float("-inf"))
            if user_id is not None:
                same_user = self.bank_owner[start:end].unsqueeze(0) == user_id.view(-1, 1)
                sim = sim.masked_fill(same_user, float("-inf"))

            cur_k = min(k, end - start)
            cur_val, cur_idx = torch.topk(sim, k=cur_k, dim=1)
            cur_idx = cur_idx + start
            if top_val is None:
                top_val, top_idx = cur_val, cur_idx
            else:
                merged_val = torch.cat([top_val, cur_val], dim=1)
                merged_idx = torch.cat([top_idx, cur_idx], dim=1)
                top_val, pick = torch.topk(merged_val, k=min(k, merged_val.size(1)), dim=1)
                top_idx = merged_idx.gather(1, pick)

        hit = torch.isfinite(top_val)
        hit_count = hit.sum(dim=1, keepdim=True).clamp_min(1)
        weights = hit.to(top_val.dtype) / hit_count
        return top_idx, weights, hit.any(dim=1)

    def _bank_aggregate(self, idx, weights, z_id, z_txt, z_img):
        """按检索结果聚合邻居谱特征，输出三个 [B, F, D] 张量。"""
        num_query = idx.size(0)
        out_id = torch.zeros_like(z_id)
        out_txt = torch.zeros_like(z_txt)
        out_img = torch.zeros_like(z_img)

        per_row = max(1, idx.size(1) * z_id.size(1) * z_id.size(2))
        rows = max(1, min(self.bank_row_chunk, int(4_000_000 / per_row)))

        for start in range(0, num_query, rows):
            end = min(start + rows, num_query)
            cur_idx = idx[start:end]
            weight = weights[start:end].to(z_id.dtype).unsqueeze(-1).unsqueeze(-1)
            out_id[start:end] = self._bank_aggregate_one(self.bank_sp_id, cur_idx, weight, self.gsa_id)
            out_txt[start:end] = self._bank_aggregate_one(self.bank_sp_txt, cur_idx, weight, self.gsa_txt)
            out_img[start:end] = self._bank_aggregate_one(self.bank_sp_img, cur_idx, weight, self.gsa_img)

        return out_id, out_txt, out_img

    def _bank_aggregate_one(self, bank, cur_idx, weight, gsa_layer):
        """单模态聚合：取出 [b, K, F, D]，按需做邻居维滤波，再加权求和。"""
        neigh = bank[cur_idx]
        if self.bank_gsa_pre_aggregate:
            neigh = torch.fft.fft(neigh, dim=1, norm="ortho")
            neigh = gsa_layer(neigh)
            neigh = torch.fft.ifft(neigh, dim=1, norm="ortho")
        return (neigh * weight).sum(dim=1)

    # ==================== 前向 ====================
    def forward(self, input_idx, seq_length, timestamp=None, current_epoch=0, user_id=None):
        B, N = input_idx.shape
        d = self.hidden_size

        # ==================== 阶段0：时域嵌入与双向轻量对齐 ====================
        seq_mask = (input_idx != 0).float()
        seq_mask_exp = seq_mask.unsqueeze(-1).expand(B, N, d)
        key_padding_mask = input_idx == 0

        E_id = self.item_embedding(input_idx) * seq_mask_exp
        E_txt = self.txt_projection(self.txt_embedding(input_idx)) * seq_mask_exp
        E_img = self.img_projection(self.img_embedding(input_idx)) * seq_mask_exp

        pos_emb = self.position_embedding.weight[:N].unsqueeze(0).repeat(B, 1, 1) * seq_mask_exp
        E_id_pos = self.dropout(self.proj_ln(E_id + pos_emb))
        E_txt_pos = self.dropout(self.proj_ln(E_txt + pos_emb))
        E_img_pos = self.dropout(self.proj_ln(E_img + pos_emb))

        attn_txt_to_id, _ = self.cross_attn_txt(
            query=E_id_pos, key=E_txt_pos, value=E_txt_pos, key_padding_mask=key_padding_mask
        )
        attn_id_to_txt, _ = self.cross_attn_txt(
            query=E_txt_pos, key=E_id_pos, value=E_id_pos, key_padding_mask=key_padding_mask
        )
        E_id_pos = E_id_pos + torch.sigmoid(self.txt_inject_gate) * self.dropout(attn_txt_to_id)
        E_txt_pos = E_txt_pos + torch.sigmoid(self.id_to_txt_gate) * self.dropout(attn_id_to_txt)

        attn_img_to_id, _ = self.cross_attn_img(
            query=E_id_pos, key=E_img_pos, value=E_img_pos, key_padding_mask=key_padding_mask
        )
        attn_id_to_img, _ = self.cross_attn_img(
            query=E_img_pos, key=E_id_pos, value=E_id_pos, key_padding_mask=key_padding_mask
        )
        E_id_pos = E_id_pos + torch.sigmoid(self.img_inject_gate) * self.dropout(attn_img_to_id)
        E_img_pos = E_img_pos + torch.sigmoid(self.id_to_img_gate) * self.dropout(attn_id_to_img)

        E_id_pos = E_id_pos * seq_mask_exp
        E_txt_pos = E_txt_pos * seq_mask_exp
        E_img_pos = E_img_pos * seq_mask_exp

        Z_id = torch.fft.rfft(E_id_pos, dim=1, norm="ortho")
        Z_txt = torch.fft.rfft(E_txt_pos, dim=1, norm="ortho")
        Z_img = torch.fft.rfft(E_img_pos, dim=1, norm="ortho")

        # ==================== 阶段1：个性化频域分支（BTPC + BGAF） ====================
        timestamp = self._prepare_timestamp(input_idx, seq_length, timestamp, N)
        time_intervals, raw_time_intervals = self._build_phase_time_signal(timestamp, seq_mask)

        Z_txt_calib, Z_img_calib, phase_stats = self._time_gated_mvu_phase_calibrate(
            Z_id, Z_txt, Z_img, time_intervals
        )

        g_intent = self._safe_complex_norm(Z_id).mean(dim=1)
        mask_id = self.filter_id(g_intent).unsqueeze(-1)
        mask_txt = self.filter_txt(g_intent).unsqueeze(-1)
        mask_img = self.filter_img(g_intent).unsqueeze(-1)

        Z_id_f = Z_id * mask_id
        Z_txt_f = Z_txt_calib * mask_txt
        Z_img_f = Z_img_calib * mask_img

        res_weights = self.res_gate(g_intent)
        w_id = res_weights[:, 0].view(B, 1, 1)
        w_txt = res_weights[:, 1].view(B, 1, 1)
        w_img = res_weights[:, 2].view(B, 1, 1)

        Z_per_id = w_id * Z_id_f + (1 - w_id) * Z_id
        Z_per_txt = w_txt * Z_txt_f + (1 - w_txt) * Z_txt_calib
        Z_per_img = w_img * Z_img_f + (1 - w_img) * Z_img_calib

        Z_per_id = self._complex_dropout(Z_per_id, self.dropout_prob)
        Z_per_txt = self._complex_dropout(Z_per_txt, self.dropout_prob)
        Z_per_img = self._complex_dropout(Z_per_img, self.dropout_prob)

        Z_per_id, Z_per_txt, Z_per_img = self._freq_cross_modal_interact(
            Z_per_id, Z_per_txt, Z_per_img, time_intervals
        )

        fp_per_id = self._get_euler_fingerprint(Z_per_id)
        fp_per_txt = self._get_euler_fingerprint(Z_per_txt)
        fp_per_img = self._get_euler_fingerprint(Z_per_img)

        # ==================== 阶段2：MCSA 协同分支 ====================
        query_fp = torch.cat([fp_per_id, fp_per_txt, fp_per_img], dim=-1)
        B = query_fp.shape[0]
        if query_fp.size(-1) != self.bank_fp_dim:
            raise ValueError(
                f"记忆库指纹维度 {self.bank_fp_dim} 与当前指纹 {query_fp.size(-1)} 不一致，"
                "请检查 hidden_size 与 max_seq_length 是否与建立记忆库时相同。"
            )

        # 退化分支：库为空或无有效邻居时取自身特征的截断梯度版本
        Z_glo_id = Z_per_id.detach()
        Z_glo_txt = Z_per_txt.detach()
        Z_glo_img = Z_per_img.detach()

        if bool(self.bank_valid.any()):
            bank_idx, bank_w, has_nb = self._bank_retrieve(query_fp, user_id, self.topk_k)
            if bool(has_nb.any()):
                Z_agg_id, Z_agg_txt, Z_agg_img = self._bank_aggregate(
                    bank_idx, bank_w, Z_per_id, Z_per_txt, Z_per_img
                )
                if not self.bank_gsa_pre_aggregate:
                    Z_agg_id = self.gsa_id(Z_agg_id.unsqueeze(1)).squeeze(1)
                    Z_agg_txt = self.gsa_txt(Z_agg_txt.unsqueeze(1)).squeeze(1)
                    Z_agg_img = self.gsa_img(Z_agg_img.unsqueeze(1)).squeeze(1)
                keep = has_nb.view(-1, 1, 1)
                Z_glo_id = torch.where(keep, Z_agg_id, Z_glo_id)
                Z_glo_txt = torch.where(keep, Z_agg_txt, Z_glo_txt)
                Z_glo_img = torch.where(keep, Z_agg_img, Z_glo_img)

        if self.training:
            self._bank_write(query_fp, Z_per_id, Z_per_txt, Z_per_img, user_id)

        fp_glo_id = self._get_euler_fingerprint(Z_glo_id)
        fp_glo_txt = self._get_euler_fingerprint(Z_glo_txt)
        fp_glo_img = self._get_euler_fingerprint(Z_glo_img)

        # ==================== 阶段3：同模态双分支 MoE 融合 ====================
        gate_id = torch.softmax(
            self.moe_id(torch.cat([fp_per_id, fp_glo_id], dim=-1)) / self.moe_temperature, dim=-1
        )
        Z_fused_id = gate_id[:, 0].view(B, 1, 1) * Z_per_id + gate_id[:, 1].view(B, 1, 1) * Z_glo_id

        gate_txt = torch.softmax(
            self.moe_txt(torch.cat([fp_per_txt, fp_glo_txt], dim=-1)) / self.moe_temperature, dim=-1
        )
        Z_fused_txt = gate_txt[:, 0].view(B, 1, 1) * Z_per_txt + gate_txt[:, 1].view(B, 1, 1) * Z_glo_txt

        gate_img = torch.softmax(
            self.moe_img(torch.cat([fp_per_img, fp_glo_img], dim=-1)) / self.moe_temperature, dim=-1
        )
        Z_fused_img = gate_img[:, 0].view(B, 1, 1) * Z_per_img + gate_img[:, 1].view(B, 1, 1) * Z_glo_img

        # 模态 Dropout 正则
        if self.training and self.modal_dropout_prob > 0:
            txt_mask = (torch.rand(B, device=Z_fused_id.device) > self.modal_dropout_prob).float()
            img_mask = (torch.rand(B, device=Z_fused_id.device) > self.modal_dropout_prob).float()
            Z_fused_txt = Z_fused_txt * txt_mask.view(B, 1, 1)
            Z_fused_img = Z_fused_img * img_mask.view(B, 1, 1)

        # ==================== 阶段4：时域还原与残差式跨模态融合 ====================
        H_id_raw = torch.fft.irfft(Z_fused_id, n=N, dim=1, norm="ortho") * seq_mask_exp
        H_txt_raw = torch.fft.irfft(Z_fused_txt, n=N, dim=1, norm="ortho") * seq_mask_exp
        H_img_raw = torch.fft.irfft(Z_fused_img, n=N, dim=1, norm="ortho") * seq_mask_exp

        H_id = self.final_ln(self.freq_residual(H_id_raw) + H_id_raw)
        H_txt = self.final_ln(self.freq_residual(H_txt_raw) + H_txt_raw)
        H_img = self.final_ln(self.freq_residual(H_img_raw) + H_img_raw)

        last_idx = seq_length - 1
        seq_out_id = self.gather_indexes(H_id, last_idx).clamp(-self.feat_clip, self.feat_clip)
        seq_out_txt = self.gather_indexes(H_txt, last_idx).clamp(-self.feat_clip, self.feat_clip)
        seq_out_img = self.gather_indexes(H_img, last_idx).clamp(-self.feat_clip, self.feat_clip)

        norm_id = F.normalize(seq_out_id, p=2, dim=-1)
        norm_txt = F.normalize(seq_out_txt, p=2, dim=-1)
        norm_img = F.normalize(seq_out_img, p=2, dim=-1)
        gate_feat = torch.cat(
            [
                norm_id,
                norm_txt,
                norm_img,
                torch.abs(norm_id - norm_txt),
                torch.abs(norm_id - norm_img),
            ],
            dim=-1,
        ).detach()
        modal_rel = torch.sigmoid(self.modal_reliability_gate(gate_feat))
        modal_rel = self.modal_reliability_floor + (1.0 - self.modal_reliability_floor) * modal_rel
        rel_txt = modal_rel[:, 0].view(B, 1, 1)
        rel_img = modal_rel[:, 1].view(B, 1, 1)

        txt_alpha = torch.sigmoid(self.txt_alpha) * self.txt_alpha_max
        img_alpha = torch.sigmoid(self.img_alpha) * self.img_alpha_max
        H_final = H_id + txt_alpha * rel_txt * H_txt + img_alpha * rel_img * H_img
        H_final = H_final * seq_mask_exp
        seq_output = self.gather_indexes(H_final, last_idx).clamp(-self.feat_clip, self.feat_clip)

        scores = torch.matmul(seq_output, self.item_embedding.weight.transpose(0, 1))

        score_txt = torch.matmul(
            seq_out_txt, self.txt_projection(self.txt_embedding.weight).transpose(0, 1)
        )
        score_img = torch.matmul(
            seq_out_img, self.img_projection(self.img_embedding.weight).transpose(0, 1)
        )

        aux_vars = {
            "Z_per_id": Z_per_id,
            "Z_per_txt": Z_per_txt,
            "Z_per_img": Z_per_img,
            "fp_per_id": fp_per_id,
            "fp_per_txt": fp_per_txt,
            "fp_per_img": fp_per_img,
            "fp_glo_id": fp_glo_id,
            "fp_glo_txt": fp_glo_txt,
            "fp_glo_img": fp_glo_img,
            "txt_alpha": txt_alpha,
            "img_alpha": img_alpha,
            "rel_txt": rel_txt.detach().mean(),
            "rel_img": rel_img.detach().mean(),
            "phase_gate": phase_stats["phase_gate"],
            "phase_theta_txt": phase_stats["phase_theta_txt"],
            "phase_theta_img": phase_stats["phase_theta_img"],
            "phase_shift_txt": phase_stats["phase_shift_txt"],
            "phase_shift_img": phase_stats["phase_shift_img"],
            "phase_time_raw": raw_time_intervals.detach().mean(),
            "score_txt": score_txt,
            "score_img": score_img,
        }

        return [E_id, E_txt, E_img], [H_final], scores, aux_vars

    def _get_user_id(self, interaction):
        user_id = self._interaction_get(interaction, self.USER_ID, None)
        if user_id is None:
            return None
        return user_id.long().view(-1)

    # ==================== 损失 ====================
    def calculate_loss(self, interaction):
        current_epoch = self.global_step // self.steps_per_epoch
        input_idx = interaction[self.ITEM_SEQ]
        seq_length = interaction[self.ITEM_SEQ_LEN]
        timestamp = self._get_timestamp(interaction)
        pos_items = interaction[self.POS_ITEM_ID]
        user_id = self._get_user_id(interaction)

        _, _, score, aux_vars = self.forward(
            input_idx, seq_length, timestamp, current_epoch, user_id
        )

        # 主损失：带标签平滑的交叉熵
        loss_rec = F.cross_entropy(score, pos_items, label_smoothing=0.1)

        # 深度监督退火：前 5 epoch 线性预热，20 epoch 后线性衰减
        if current_epoch < 5:
            deep_warmup = current_epoch / 5
        elif current_epoch < 20:
            deep_warmup = 1.0
        else:
            deep_warmup = max(0.2, 1.0 - (current_epoch - 20) / 30)

        loss_deep = torch.tensor(0.0, device=score.device)
        if self.lambda_deep > 0 and deep_warmup > 0:
            loss_txt = F.cross_entropy(
                aux_vars["score_txt"], pos_items, label_smoothing=0.1
            )
            loss_img = F.cross_entropy(
                aux_vars["score_img"], pos_items, label_smoothing=0.1
            )
            loss_deep = (loss_txt + loss_img) / 2.0
            loss_deep = torch.nan_to_num(loss_deep, nan=0.0, posinf=10.0, neginf=0.0)

        total_loss = loss_rec + deep_warmup * self.lambda_deep * loss_deep

        self.global_step += 1

        if self.global_step % 100 == 0:
            print(
                f"DEBUG [epoch {current_epoch}, step {self.global_step.item()}] | "
                f"rec={loss_rec.item():.4f}, deep={loss_deep.item():.4f} | "
                f"alpha=[txt={aux_vars['txt_alpha'].item():.3f}, "
                f"img={aux_vars['img_alpha'].item():.3f}] | "
                f"rel=[txt={aux_vars['rel_txt'].item():.3f}, "
                f"img={aux_vars['rel_img'].item():.3f}] | "
                f"phase=[gate={aux_vars['phase_gate'].item():.3f}, "
                f"theta_txt={aux_vars['phase_theta_txt'].item():.4f}, "
                f"theta_img={aux_vars['phase_theta_img'].item():.4f}, "
                f"shift_txt={aux_vars['phase_shift_txt'].item():.4f}, "
                f"shift_img={aux_vars['phase_shift_img'].item():.4f}, "
                f"time_raw={aux_vars['phase_time_raw'].item():.4f}]"
            )

        return total_loss

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        timestamp = self._get_timestamp(interaction)
        user_id = self._get_user_id(interaction)
        _, _, scores, _ = self.forward(item_seq, item_seq_len, timestamp, 0, user_id)
        test_item = interaction[self.ITEM_ID]
        return scores.gather(1, test_item.unsqueeze(1)).squeeze(1)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        timestamp = self._get_timestamp(interaction)
        user_id = self._get_user_id(interaction)
        _, _, score, _ = self.forward(item_seq, item_seq_len, timestamp, 0, user_id)
        return score
