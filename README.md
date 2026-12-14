# BGSMSR

Official implementation of **BGSMSR**: multimodal sequential recommendation with behavior-guided spectral filtering, phase calibration and collaborative spectrum retrieval.

## 环境配置

Python 3.10，PyTorch 2.2.0 + CUDA 12.1。

```bash
pip install -r requirements.txt
```

`requirements.txt` 已包含 `recbole==1.2.1`，使用 PyPI 官方版本即可，仓库内无需额外放置 RecBole 源码副本。

## 文件结构

```
BGSMSR/
├── README.md
├── requirements.txt
├── .gitignore
├── run_BGSMSR.py                # 运行入口
├── recbole_model/
│   ├── __init__.py
│   └── BGSMSR.py                # 模型实现
├── config/
│   ├── data.yaml                # 数据与评测通用配置
│   └── BGSMSR_{Beauty,Games,Toys}.yaml
└── dataset/
    ├── Beauty/
    │   ├── Beauty.inter
    │   ├── txt_emb.pt
    │   └── img_emb.pt
    ├── Games/                   # 结构同 Beauty
    └── Toys/                    # 结构同 Beauty
```

数据集需自备：`<Dataset>.inter` 为 `user_id  item_id  timestamp` 三列（tab 分隔），`txt_emb.pt` / `img_emb.pt` 为 768 维预提取的文本与图像特征。解压后放入 `dataset/<Dataset>/` 即可运行。

## 运行

```bash
python run_BGSMSR.py Beauty
python run_BGSMSR.py Games
python run_BGSMSR.py Toys
```

验证指标为 NDCG@20，早停耐心值 10；训练日志与 checkpoint 保存在 `log/`、`saved/` 目录。
