# BGSMSR

Official implementation of **BGSMSR**: multimodal sequential recommendation with behavior-guided spectral filtering, phase calibration and collaborative spectrum retrieval.

## Environment Setup

Python 3.10, PyTorch 2.2.0 + CUDA 12.1.

```bash
pip install -r requirements.txt
```

`requirements.txt` includes `recbole==1.2.1`. Please use the official PyPI release; no bundled copy of RecBole is required inside this repository.

## File Structure

```
BGSMSR/
├── README.md
├── requirements.txt
├── .gitignore
├── run_BGSMSR.py                # training & evaluation entry
├── recbole_model/
│   ├── __init__.py
│   └── BGSMSR.py                # model implementation
├── config/
│   ├── data.yaml                # general data & evaluation settings
│   └── BGSMSR_{Beauty,Games,Toys}.yaml
└── dataset/                     # put the downloaded data here
    ├── Beauty/
    │   ├── Beauty.inter
    │   ├── txt_emb.pt
    │   └── img_emb.pt
    ├── Games/                   # same layout as Beauty
    └── Toys/                    # same layout as Beauty
```

## Data Preparation

The preprocessed data splits and pre-extracted multimodal features for Beauty, Games and Toys are publicly available at:

> **Google Drive**: <https://drive.google.com/drive/folders/1otLQbIquJWtpYq5O8ZdkjBrghrloy8S5?usp=sharing>

Download the package and place the three dataset folders under `dataset/`:

```
dataset/
├── Beauty/
│   ├── Beauty.inter
│   ├── txt_emb.pt
│   └── img_emb.pt
├── Games/
│   ├── Games.inter
│   ├── txt_emb.pt
│   └── img_emb.pt
└── Toys/
    ├── Toys.inter
    ├── txt_emb.pt
    └── img_emb.pt
```

Each `<Dataset>.inter` file is tab-separated with three columns, `user_id`, `item_id`, `timestamp`; `txt_emb.pt` and `img_emb.pt` store 768-dimensional pre-extracted text and image features.

The original Amazon Reviews dataset is publicly available at <https://jmcauley.ucsd.edu/data/amazon/>.

## Run

```bash
python run_BGSMSR.py Beauty
python run_BGSMSR.py Games
python run_BGSMSR.py Toys
```

The validation metric is NDCG@20 with early-stopping patience 10. Training logs and checkpoints are saved to `log/` and `saved/` respectively.

The default training batch size is 2048 (1024 for Toys), which assumes a GPU with at least 8 GB memory. If you hit out-of-memory errors, lower `train_batch_size` in `config/BGSMSR_<Dataset>.yaml`.

Note: the interaction file must be named `dataset/<Dataset>/<Dataset>.inter`. If the downloaded Toys split is named `Toys_and_Games.inter`, rename it to `Toys.inter` before running.