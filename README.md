# IOIFormer: Bridging Mobility Semantics and Neural Computation for Origin-Destination Flow Prediction

This repository contains the official PyTorch implementation of **IOIFormer**, an origin-destination (OD) flow prediction model that derives computational designs from mobility semantics and develops corresponding neural operators. It captures both individual flow formation and global flow interactions.

## Overview

Given location attributes and pairwise distances, IOIFormer estimates the OD flow matrix. The model first initializes a latent OD representation from origin attributes, destination attributes, and distances. It then stacks IOIFormer layers, each comprising:

- **IOAttn**, realizes key concepts of Intervening Opportunity Theory to incorporate flow-formation mechanisms into neural computation;
- **DGInter**, which organizes OD pairs into semantic neighborhoods and enables efficient interactions among related OD pairs; and
- a **gated FFN** for nonlinear feature transformation.

<p align="center">
  <img src="assets/architecture.png" alt="IOIFormer architecture" width="100%">
</p>

## Requirements

- Python 3.10 or later
- NVIDIA GPU with CUDA support
- CUDA-enabled PyTorch

Install the remaining Python dependencies in your environment:

```bash
pip install numpy pandas scipy scikit-learn tqdm wandb
```

Install PyTorch following the [official instructions](https://pytorch.org/get-started/locally/) for your CUDA version. The current implementation explicitly places the model and batches on CUDA, so CPU-only execution is not supported without code changes.

## Quick Start

The processed dataset is included in `dataset/ODDataset.pt`. From the repository root, run:

```bash
python main.py
```

By default, this command trains IOIFormer and then evaluates the best validation checkpoint on the test split. Training artifacts are saved under `out/checkpoints/`.

## Configuration

All run settings are defined in the `config` dictionary at the top of [`main.py`](main.py). The default configuration uses:

| Setting                             |         Default |
| ----------------------------------- | --------------: |
| Train / validation / test split     | 80% / 10% / 10% |
| Batch size                          |               4 |
| Maximum epochs                      |             500 |
| Early-stopping patience             |              20 |
| Learning rate                       |            1e-4 |
| Hidden dimension                    |              32 |
| IOIFormer layers                    |               4 |
| Attention heads                     |               2 |
| Distance-ordered convolution kernel |               9 |

To change between training and evaluation, edit `train`, `test`, and the checkpoint paths in this dictionary. To use Weights & Biases logging, set `wandb` to `True` and authenticate with your W&B account.

## Data

The released `dataset/ODDataset.pt` is the preprocessed dataset used by default. To preprocess raw data, set `use_processed_dataset` to `False` in `main.py` and organize each city as follows:

```text
dataset/
`-- raw/
    `-- <city_id>/
        |-- demos.npy    # demographic features, shape [N, D_1]
        |-- pois.npy     # POI features, shape [N, D_2]
        |-- dis.npy      # pairwise distance matrix, shape [N, N]
        `-- od.npy       # OD flow matrix, shape [N, N]
```

Here, `N` is the number of zones in a city. The preprocessing pipeline concatenates demographic and POI features, applies a log transform to OD flows, and normalizes attributes, distances, and flows using statistics from the training split.

## Evaluation

The evaluation routine reports OD-matrix metrics including CPC, RMSE, NRMSE, MAE, MAPE, SMAPE, cosine similarity, and Jensen-Shannon divergences for inflow, outflow, and OD-flow distributions. See [`utils/metrics.py`](utils/metrics.py) for their implementations.

<p align="center">
  <img src="assets/results.png" alt="Ground-truth and predicted OD flows" width="95%">
</p>

## Repository Structure

```text
.
|-- main.py                 # training and evaluation entry point
|-- models/
|   |-- predictor.py         # IOIFormer and OD prediction head
|   |-- trainer.py           # training and validation loop
|   `-- eval.py              # test evaluation
|-- dataset/
|   |-- graph_dataset.py     # data loading and preprocessing
|   `-- ODDataset.pt         # released processed dataset
|-- utils/
|   |-- metrics.py           # evaluation metrics
|   `-- utils.py             # general utilities
`-- assets/
```

## Citation

Citation information will be added upon publication.
