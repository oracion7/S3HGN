# S3HGN

This is the official source code for the paper **"Simplified Self-Supervised Learning for Hybrid Propagation Graph-based Recommendation"** (*Neural Networks*, Vol. 185, 2025, DOI: [10.1016/j.neunet.2025.107145](https://doi.org/10.1016/j.neunet.2025.107145)).

## Introduction

Graph Convolutional Network (GCN) based recommenders face three key challenges: effectively capturing both low-order and high-order graph connectivity, mitigating data sparsity, and resisting noise amplified by neighborhood aggregation. Existing graph contrastive learning approaches typically rely on dual graph encoders with structural augmentations or noise injection, incurring substantial computational overhead. S3HGN addresses these issues with two core designs:

- **Linear and nonlinear hybrid propagation**: linear propagation in the first two layers captures low-order connectivity, while a Gumbel-Softmax gating module in the deeper layers adaptively selects between linear and nonlinear propagation for high-order representation learning;
- **Simplified self-supervised learning**: contrastive views are generated directly by applying dropout twice to the final user/item representations without extra graph propagation passes, reducing complexity while improving robustness against noisy interactions.

Extensive experiments on three public benchmarks demonstrate that S3HGN consistently outperforms state-of-the-art graph-based collaborative filtering baselines in both accuracy and robustness.

## Requirements

- Python >= 3.7
- PyTorch (CUDA required)
- numpy, pandas, scipy, scikit-learn, tensorboardX, openpyxl

```bash
pip install -r requirements.txt
```

## Dataset

Three benchmarks are evaluated in the paper: **Ciao**, **Yelp**, and **CB12**. Ciao and Yelp are included under `src/data/` (note that the bundled Yelp snapshot is a smaller subset than the full crawl reported in the paper). **CB12** must be downloaded from Kaggle; please follow the instructions in `src/data/cb12/README.txt` to place `ratings.txt` under `src/data/cb12/`. Train/validation/test splits are automatically generated and cached under `src/data/<dataset>/output/` on the first run.

## Quick Start

All paths are relative to `src/`, so run commands from inside `src/`.

### Training S3HGN

```bash
cd src
python main.py --model S3HGN --dataset ciao
```

Or launch training with custom hyper-parameters:

```bash
python main.py --model S3HGN \
               --dataset [DATASET] \
               --lambda1 [LAMBDA1] \
               --lambda2 [LAMBDA2] \
               --gamma [GAMMA] \
               --drop_rate [DROP_RATE] \
               --lr [LEARNING_RATE]
```

The default hyper-parameters match the paper settings: `embedding_dim=64`, `bpr_batch=2048`, `lr=0.001`, `lambda1=1e-5`, `lambda2=1e-4`, `gamma=0.5`, `drop_rate=0.5`, `tau_start=0.7`, `tau_min=0.01`, `tau_decay=0.005`, `keep_prob=0.6`, and `non_linear_acti=elu`. Checkpoints and evaluation results are saved under `src/checkpoints/` and `src/excel/`, respectively.

### Training ablations and baselines

```bash
cd src
# Ablations
python main.py --model S3HGN_None --dataset ciao
python main.py --model S3HGN_Aug  --dataset ciao --aug_type 0   # 0: ND, 1: ED, 2: RW

# Baselines
python main.py --model BPR      --dataset ciao
python main.py --model LightGCN --dataset ciao
python main.py --model HMLET    --dataset ciao
python main.py --model SGL      --dataset ciao --aug_type 0     # 0: ND, 1: ED, 2: RW
```

Full command-line options can be found in `parse_args()` of `src/parse.py`.

## Citation

If you find this work useful for your research, please cite:

```bibtex
@article{zhou2025s3hgn,
  title={Simplified self-supervised learning for hybrid propagation graph-based recommendation},
  author={Zhou, Jianing and Liao, Jie and Zhu, Xi and Wen, Junhao and Zhou, Wei},
  journal={Neural Networks},
  volume={185},
  pages={107145},
  year={2025},
  publisher={Elsevier},
  doi={10.1016/j.neunet.2025.107145}
}
```

## Acknowledgement

This repository builds upon [LightGCN](https://github.com/kuandeng/LightGCN), [HMLET](https://github.com/chanwoo-yo/HMLET), and [SGL](https://github.com/wujcan/SGL). Thanks for their open-source contributions.
