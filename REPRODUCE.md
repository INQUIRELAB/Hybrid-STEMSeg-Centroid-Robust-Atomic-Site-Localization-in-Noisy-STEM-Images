# Reproduction guide

Run every command from the repository root with the environment from `README.md` active. In the paths below, `RCE` stands for `results_communications_engineering` and `FU` for `RCE/hpo_optimized/reviewer_followup`.

## Resources

- One CUDA GPU with about 12 GB of memory. A single training run took about 18 minutes on average on an RTX 3080 Ti.
- About 50 GB of free disk for the full pipeline: roughly 10 GB of data, 25 GB of checkpoints, and space for results.
- 16 GB of RAM or more. Training keeps its shards in memory. Set `GAN_SEG_PRELOAD_SHARDS=0` to read them from disk and use less memory.
- Internet access on first use, to fetch the datasets and the pretrained ResNet-34 and MiT-B0 weights.

For long runs, start the pipeline in the background, for example `nohup python -m gan_seg.run_pipeline all > pipeline.log 2>&1 &`. The main training stages skip completed runs and resume interrupted ones.

## 1. Data

```bash
python scripts/prepare_datasets.py
```

See `data/README.md` for details.

## 2. Shared training settings

`gan_seg/train_benchmark.py` trains all five architectures.

| Setting | Value |
|---|---|
| Input | 256×256 single-channel patches |
| Batch size | 8 |
| Epochs | up to 100, early stopping after 15 epochs without improvement |
| Optimizer | AdamW for SegFormer and Adam for the others, except in the fixed-setting protocols below |
| Weight decay | 1e-4 |
| Schedule | `ReduceLROnPlateau`, factor 0.5, patience 5 |
| Loss | BCE with `pos_weight` 18 + 0.5 × soft Dice |
| Checkpoint selection | validation loss that improves by more than 1e-4 |

Each run directory contains `gan_seg_best.pt`, `gan_seg_last.pt`, `config.json`, and `train_log.jsonl`. To train one model by hand:

```bash
python -m gan_seg.train_benchmark --model unet --processed data/processed/sm_bfo_com \
  --lr 5e-4 --optimizer adam --seed 42 --num-workers 2 --save gan_seg/checkpoints_custom/unet
```

Add `--resume` to continue an interrupted run. This command defaults to Adam, so pass `--optimizer adamw` when training SegFormer by hand. Evaluation modules look for checkpoints in the fixed locations listed below.

## 3. Training the models

### 3.1 Diagnostic split

```bash
python -m gan_seg.ce_arch_hpo_pipeline --phase all        # 22 runs, selection, evaluation
python -m gan_seg.ce_arch_hpo_pipeline --phase selected   # or only the 5 winning settings
```

The search tries learning rates 5e-5, 1e-4, 2e-4, and 5e-4, plus 1e-3 for U-Net and Hybrid-NoTransformer, with seed 42. Trials go to `gan_seg/checkpoints_hpo_search/` and winners to `gan_seg/checkpoints_hpo_optimized/<model>/`. The configs in `experiments/configs/com/` train the same winners one at a time.

### 3.2 Ablations

```bash
python -m gan_seg.ce_arch_hpo_pipeline --phase ablate
```

This trains SegFormer with Adam at 1e-4 and 2e-4 (`gan_seg/checkpoints_hpo_ablation/`) and trains Hybrid-STEMSeg and SegFormer with `pos_weight` 1, 5, and 10 (`gan_seg/checkpoints_pos_weight_ablation/`).

### 3.3 Parent-holdout splits

```bash
python -m gan_seg.ce_arch_hpo_parent_holdout --phase all        # about 70 runs
python -m gan_seg.ce_arch_hpo_parent_holdout --phase selected   # or only the 15 winning settings
python -m gan_seg.ce_reviewer_resolution --phase parent         # matched protocol, 15 runs
```

The nested search uses the same four learning rates inside each split. If the best value is at an edge of the grid, one extra value (2e-5 or 1e-3) is tried. Selection uses validation loss only, and the training seed equals the split seed. Use `--seeds 42` or `--models unet,segformer` to train a subset. Winners go to `gan_seg/checkpoints_hpo_parent_holdout/s<seed>/<model>/`.

The matched protocol trains every model with Adam at 2e-4 and saves to `RCE/reviewer_resolution/checkpoints_parent_holdout/s<seed>_<model>/`.

### Selected learning rates

| Model | Diagnostic | Holdout 42 | Holdout 101 | Holdout 202 |
|---|---|---|---|---|
| Hybrid-STEMSeg | 2e-4 | 2e-4 | 5e-5 | 2e-5 |
| Hybrid-NoTransformer | 1e-3 | 1e-4 | 5e-5 | 2e-5 |
| U-Net | 5e-4 | 5e-4 | 1e-4 | 2e-5 |
| DeepLabV3+ | 1e-4 | 5e-4 | 5e-5 | 2e-5 |
| SegFormer (AdamW) | 1e-4 | 2e-4 | 5e-5 | 2e-5 |

### 3.4 Individual-column targets

```bash
python -m gan_seg.ce_eval_individual_column_parent_holdout --phase train
python -m gan_seg.ce_update_alt_target_comparisons --phase train
```

- Holdout splits: Hybrid-STEMSeg, U-Net, and SegFormer at 2e-4, with `pos_weight` set to the background-to-foreground ratio of each training split (about 4). Saved to `gan_seg/checkpoints_individual_column_parent_holdout/`.
- Diagnostic split, fixed settings: four models at 2e-4 with Adam, AtomAI U-Net (1e-3, Dice loss), and AtomSegNet (1e-3, BCE loss). Configs are in `experiments/configs/xy_atms/` and runs go to `gan_seg/checkpoints_runs/`.
- Diagnostic split, transferred settings: the diagnostic winners' learning rates with `pos_weight` 18 and 3.2. Saved to `gan_seg/checkpoints_alt_target_hpo/`.

## 4. Evaluation

`bash evaluate_all.sh` runs everything below in order. Run a single module with `python -m gan_seg.<module>`. Every `ce_eval_*` module accepts `--smoke` for a short test. A smoke run writes to the same output directory, so delete its outputs before the full run.

### Diagnostic split

| Command (`python -m gan_seg.…`) | Analysis | Output |
|---|---|---|
| `ce_arch_hpo_pipeline --phase eval` | Centroid F1 under Gaussian noise σ = 0 to 2 | `RCE/hpo_optimized/robustness/` |
| `ce_reviewer_hpo_followup --phase audits` | Class balance and nominal pixel scale | `FU/audits/` |
| `ce_reviewer_hpo_followup --phase matching` | Greedy, sorted-greedy, Hungarian, and Sinkhorn matching | `FU/matching_comparison/` |
| `ce_reviewer_hpo_followup --phase downstream` | Blur, Poisson, contrast, and mixed corruptions; threshold and tolerance sensitivity | `FU/physical_corruptions/`, `FU/centroid_sensitivity/` |
| `ce_recalc_structural_errors` | Structural errors with coverage and frame-level uncertainty | `FU/structural_errors_v2/` |
| `ce_verify_com_vs_atms` | Meaning of the `xy_COM` and `xy_atms` annotations | `FU/com_vs_atms_provenance/` |
| `ce_efficiency_benchmark` | Parameters, latency, and memory (no checkpoints needed) | `RCE/efficiency/` |
| `ce_reviewer_hpo_followup --phase all_trials` | Robustness of every search trial and optimizer control | `FU/all_trials_robustness/` |
| `ce_reviewer_hpo_followup --phase pos_weight` | Positive-class-weight ablation | `FU/pos_weight_ablation/` |

### External adaptation

| Command | Protocol | Output |
|---|---|---|
| `ce_reviewer_hpo_followup --phase ptfe` | K = 0, 1, 3, 5, 10; seeds 42, 101, 202; Adam 1e-4; up to 40 epochs, patience 10 | `FU/ptfe_heldout/` |
| `ce_reviewer_hpo_followup --phase foundry` | K = 0, 1, 3, 5, 10; seeds 101, 202, 303; AdamW 3e-4; up to 80 epochs, patience 12 | `FU/foundry_fewshot/` |

Both start from the diagnostic winners for Hybrid-STEMSeg, U-Net, DeepLabV3+, and SegFormer.

### Parent-holdout splits

Run these in the listed order, because later analyses reuse cached predictions from earlier ones. Outputs are in `FU/<directory>/`.

| Command | Analysis | Directory |
|---|---|---|
| `ce_arch_hpo_parent_holdout --phase eval` | Test F1 of the selected models | `parent_holdout_hpo` |
| `ce_eval_parent_holdout_geometry` | Detection, localization, and spacing errors per parent | `parent_holdout_geometry` |
| `ce_audit_reference_raster_floor` | Error introduced by mask rasterization | `reference_raster_floor` |
| `ce_eval_match_tolerance_empty_patch` | Matching tolerance and empty-patch handling | `match_tolerance_empty_patch` |
| `ce_investigate_sm70_spacing` | Coarse sampling of `Sm_7_0` | `sm70_investigation` |
| `ce_eval_lattice_deformation` | Relative lattice deformation | `lattice_deformation` |
| `ce_eval_conventional_gaussian` | Conventional 2D Gaussian fitting | `conventional_gaussian` |
| `ce_eval_scan_distortion` | Scan shear, jitter, and drift | `scan_distortion` |
| `ce_eval_blind_spatial_scale` | Image-only scale estimation | `blind_spatial_scale` |
| `ce_eval_coordinate_alignment` | Offset between intensity peaks and annotations | `coordinate_alignment` |
| `ce_eval_equal_area_scale` | Scale normalization over equal areas | `equal_area_scale` |
| `ce_eval_matched_region_structure` | Full-frame versus patch structural measurement | `matched_region_structure` |
| `ce_eval_fair_conventional` | Conventional comparison on common regions | `fair_conventional` |
| `ce_eval_essential_corrections --task ALL` | Refined analyses E1–E7 | `essential_corrections` |

E1 compares against a constant field on the same sites. E2 applies noise in normalized units for the equal-area test. E3 aggregates repeated parents. E4 scores against original and corrected references. E5 measures structure on common sites. E6 compares optimal and greedy matching. E7 audits the hyperparameter search and needs the full grid.

### Individual columns and additional analyses

| Command | Analysis | Directory in `FU` |
|---|---|---|
| `ce_eval_individual_column_parent_holdout --phase eval` | Recall and error for Bi/Sm and Fe columns | `individual_column_parent_holdout` |
| `ce_update_alt_target_comparisons --phase audit` then `--phase eval` | Target and baseline comparison on the diagnostic split | `alt_target_comparisons` |
| `ce_eval_recommended_analyses --task ALL` | A1 five noise draws, A2 paired statistics, A3 column recovery, A4 calibration | `recommended_analyses` |
| `ce_eval_a1_micro_p202 --task A1R` | A1 rescored with micro-F1 over all crops | `recommended_analyses` |
| `ce_eval_a1_micro_p202 --task P202` | Selection sensitivity on split 202 (needs the full grid) | `recommended_analyses` |

## 5. Notes on reproducibility

- Splits, crops, and noise draws use fixed seeds. GPU nondeterminism and library versions can still shift trained weights slightly, and a rerun of the search may pick a neighboring learning rate. Use `--fast` to hold the published choices fixed.
- `ce_arch_hpo_pipeline`, `ce_reviewer_hpo_followup`, and `ce_reviewer_resolution` draw noise on the compute device, so CPU and GPU runs produce different noise samples. They also average F1 per patch and count empty patches with no detections as F1 = 1. The later `ce_eval_*` analyses report pooled and populated-patch metrics.
- The Sm-BFO file has no pixel-size metadata. Values in ångström or picometers are estimates anchored to the lattice constant.
- Cached predictions are reused automatically. After retraining a model, delete the affected `eval_cache/` directories and summaries under `RCE`.
