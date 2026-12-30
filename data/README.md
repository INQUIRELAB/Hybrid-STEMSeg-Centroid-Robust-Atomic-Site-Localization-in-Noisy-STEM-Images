# Datasets

No image data is stored in this repository. One command downloads the public sources, rebuilds every processed dataset, and checks the result against `split_recipe_sm_bfo_com.json`:

```bash
python scripts/prepare_datasets.py
```

Use `--stages` to build a subset (`diagnostic`, `xy_atms`, `holdout`, `individual`, `external`) or `--stages verify` to recheck existing data. Allow about 12 GB of disk and 16 GB of RAM. Building all splits can take a few hours.

| Dataset | Source | Download script |
|---|---|---|
| Sm-BFO composition series (2.2 GB) | [Zenodo 4876786](https://zenodo.org/records/4876786), DOI [10.13139/ORNLNCCS/1773704](https://doi.org/10.13139/ORNLNCCS/1773704) | `scripts/download_sm_bfo_dataset.py` or `scripts/download_atomai_smbfo.py` |
| Pt/Fe single-atom STEM (0.56 GB) | DOI [10.5281/zenodo.5931544](https://doi.org/10.5281/zenodo.5931544) | `scripts/download_jacs_single_atom_tem_dataset.py` |
| Foundry atom-locating benchmark (0.23 GB) | DOI [10.18126/e73h-3w6n](https://doi.org/10.18126/e73h-3w6n) | `scripts/download_foundry_wei_benchmark.py` |

Each script verifies a SHA-256 checksum. If a download fails, fetch the file manually, save it at the path below, and rerun the script. The Foundry script also accepts a mirror through `--url`. The Sm-BFO file is a pickled NumPy object, so load it only from the official source.

| Manual download | Save as |
|---|---|
| `composition_series_dict_full.npy` | `data/SmBFO_composition_series.npy` |
| `Supplementary_data_ja-2021-12466d.zip` | `external_stem_data/jacs_single_atom_TEM/Supplementary_data_ja-2021-12466d.zip` |
| `wei_atom.h5` | `external_stem_data/foundry_wei_atom_locating/wei_atom.h5` |

## Sm-BFO

The raw file `data/SmBFO_composition_series.npy` holds 14 experimental HAADF-STEM parent frames. Keys such as `Sm_7_3` give the Sm percentage and the frame index. Fields used here, with coordinates in `(y, x)` pixels:

- `main_image`: 2D image.
- `xy_COM`: center of mass of each unit cell, equal to `(4 * PCOM + NCOM) / 5`.
- `xy_atms`: individual columns as `(y, x, class)`, where class 1 is Bi/Sm (A-site) and class 0 is Fe (B-site).
- `PCOM`, `NCOM`, `Pxy`, `a`, `b`, `Vol`: per-cell sublattice centers, displacement, lattice vectors, and cell area.

`Sm_7_0` was sampled about twice as coarsely as the other frames. Keep the raw file after preprocessing, because many analyses read it directly.

### Preprocessing

1. Replace NaN and infinite pixel values with 0.
2. Draw random 256×256 crops: 400 per training frame and 100 per validation or test frame. Crops with standard deviation below 1e-3 are redrawn, with at most 10 attempts.
3. Z-score each crop and clip to [-6, 6].
4. Build the target mask from the maximum of Gaussians (σ = 3 px) at each site inside the crop, thresholded at 0.25.
5. Save `images` and `masks` arrays of shape `(N, 1, 256, 256)` in `.npz` shards with a `manifest.json`.

Crop sampling uses `numpy.random.default_rng(seed + 1)` for training, `seed + 2` for validation, and `seed + 3` for testing.

### Diagnostic split (11 train / 3 validation)

`Sm_7_0` is kept in training. The other frames are sorted by the number of annotated columns per megapixel, and three evenly spaced frames are held out: `Sm_0_2`, `Sm_20_1`, and `Sm_7_3`. This gives 4,400 training and 300 validation patches.

```bash
python -m gan_seg.preprocess_dataset --out data/processed/sm_bfo_com
python -m gan_seg.preprocess_dataset --use-atms --out data/processed/sm_bfo_centroid
```

### Parent-holdout splits (9 train / 2 validation / 3 test)

For each seed, the sorted keys are permuted and assigned 3 to test, 2 to validation, and 9 to training. Each split has 3,600 / 200 / 300 patches.

| Seed | Validation | Test |
|---|---|---|
| 42 | `Sm_0_0`, `Sm_10_0` | `Sm_13_1`, `Sm_20_0`, `Sm_7_0` |
| 101 | `Sm_0_1`, `Sm_20_0` | `Sm_10_0`, `Sm_7_0`, `Sm_7_4` |
| 202 | `Sm_10_0`, `Sm_7_0` | `Sm_0_0`, `Sm_20_0`, `Sm_20_1` |

```bash
python -m gan_seg.ce_reviewer_resolution --phase prepare
python -m gan_seg.ce_eval_individual_column_parent_holdout --phase preprocess
```

The first command writes `xy_COM` targets to `results_communications_engineering/reviewer_resolution/data_parent_holdout/`. The second writes `xy_atms` targets for the same crops to `results_communications_engineering/hpo_optimized/reviewer_followup/individual_column_parent_holdout/data/`.

## Pt/Fe single-atom data

Stored in `external_stem_data/jacs_single_atom_TEM/`. The 24 manually labelled frames (21 Pt, 3 Fe) are paired with their CSV coordinates in `gan_seg/jacs_data.py`. Images are center-cropped to a multiple of 8 px and z-scored, and masks use σ = 3 px. Five frames chosen with seed 42 form the fixed test set.

## Foundry benchmark

Stored in `external_stem_data/foundry_wei_atom_locating/`. The 299 images are cached as NPZ files. Keep `wei_atom.h5`, because material categories are read from it. Images are center-cropped to at most 512 px and to a multiple of 16 px, then z-scored, and masks use σ = 2.5 px. A category-stratified split with seed 42 gives 209 / 45 / 45 frames (`gan_seg/foundry_data.py`).
