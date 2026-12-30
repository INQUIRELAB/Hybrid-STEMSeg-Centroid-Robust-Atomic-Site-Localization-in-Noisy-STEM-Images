# Hybrid-STEMSeg: centroid-robust atomic-site localization in noisy STEM images

Hybrid-STEMSeg is a binary segmentation network that combines a U-Net-style convolutional encoder–decoder with a Transformer bottleneck. Atomic sites are recovered from the predicted mask as the centroids of connected components. This repository contains the code to rebuild the datasets, train every model, and rerun the evaluations.

The main dataset is experimental HAADF-STEM of an Sm-doped BiFeO₃ (Sm-BFO) composition series. The primary target, `xy_COM`, is the center of mass of each five-column unit cell. A secondary target, `xy_atms`, marks the individual Bi/Sm and Fe columns.

Datasets and trained weights are too large for GitHub. Scripts download the public data and rebuild the exact splits, and `REPRODUCE.md` explains how to train each model.

## Installation

You need Python 3.10 or newer and a CUDA GPU for training. The experiments ran on one 12 GB GPU (RTX 3080 Ti).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands from the repository root.

## Quick start

Build the diagnostic split and train Hybrid-STEMSeg with its selected settings:

```bash
python scripts/prepare_datasets.py --stages diagnostic
python -m gan_seg.train_benchmark --config experiments/configs/com/hybrid_nogan_sm_bfo_com_seed42.json
python -m gan_seg.ce_arch_hpo_pipeline --phase eval
```

## Reproducing the full study

```bash
python scripts/prepare_datasets.py            # download and build all datasets
python -m gan_seg.run_pipeline all            # full hyperparameter search and all evaluations
```

The full pipeline trains about 140 models and takes roughly two to three GPU-days. To train only the winning settings found in the study:

```bash
python -m gan_seg.run_pipeline all --fast
```

Stages can be run separately. `python -m gan_seg.run_pipeline --list` shows what each stage runs.

| Stage | Contents |
|---|---|
| `train-diagnostic` | Learning-rate search for five architectures on the 11/3 split |
| `train-ablations` | Optimizer and positive-class-weight ablations |
| `train-holdout` | Nested search and matched-setting training on three 9/2/3 parent-holdout splits |
| `train-individual` | Models trained on individual-column targets, including AtomAI and AtomSegNet |
| `eval-diagnostic` | Noise and corruption robustness, matching methods, structural errors, efficiency |
| `eval-ablations` | Evaluation of all search trials and ablations |
| `eval-external` | Few-shot adaptation to the Pt/Fe and Foundry datasets |
| `eval-holdout` | Geometry, matching tolerance, lattice deformation, conventional fitting, scale, scan distortion |
| `eval-individual` | Evaluation on individual-column targets |
| `eval-additional` | Repeated noise draws, paired statistics, column recovery, calibration, selection sensitivity |

`bash evaluate_all.sh` runs all evaluation stages on existing checkpoints.

## Models

| Model | Key | Architecture |
|---|---|---|
| Hybrid-STEMSeg | `hybrid-nogan` | CNN encoder–decoder with Transformer bottleneck (`gan_seg/model.py`) |
| Hybrid-NoTransformer | `hybrid-notransformer` | Same network with the Transformer bottleneck removed |
| U-Net | `unet` | `segmentation_models_pytorch` U-Net, ResNet-34 encoder |
| DeepLabV3+ | `deeplabv3plus` | `segmentation_models_pytorch` DeepLabV3+, ResNet-34 encoder |
| SegFormer | `segformer` | Hugging Face `nvidia/mit-b0` |

Models are trained with a weighted binary cross-entropy plus Dice loss. Predictions are thresholded at probability 0.5, and centroids are matched to reference sites within 6 px unless an analysis states otherwise.

## Repository layout

| Path | Contents |
|---|---|
| `REPRODUCE.md` | Training settings, commands for every experiment, and output locations |
| `data/README.md` | Dataset sources, splits, and preprocessing |
| `data/split_recipe_sm_bfo_com.json` | Reference splits and checksums |
| `scripts/` | Dataset download and preparation |
| `experiments/configs/` | Training configs for individual models |
| `gan_seg/train_benchmark.py` | Training loop and model factory |
| `gan_seg/run_pipeline.py` | Runs experiment stages in order |
| `gan_seg/ce_*.py` | Experiment and evaluation modules |
| `EXCLUDED.md` | What is left out of this repository and why |

Generated results go to `results_communications_engineering/`.

## Citation

Please cite the associated publication when using this code, and cite the datasets listed in `data/README.md`.

## License

Original INQUIRE Lab code is licensed under PolyForm Noncommercial License 1.0.0. Original INQUIRE Lab datasets, figures, and documentation are licensed under CC BY-NC 4.0. See [LICENSE](LICENSE) for scope and the full license texts. Materials from other rights holders retain their original terms. This includes the public datasets, pretrained weights (SegFormer `nvidia/mit-b0`, ResNet-34 encoders), and the MIT-licensed AtomSegNet architecture in `gan_seg/models_atomsegnet.py`.
