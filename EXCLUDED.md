# Excluded from this repository

## Large files

- **Raw and processed datasets.** Download and rebuild them with `python scripts/prepare_datasets.py`. See `data/README.md`.
- **Trained checkpoints.** Individual files reach about 100 MB and the full set is over 20 GB. Train them with the commands in `REPRODUCE.md`.
- **Generated results and prediction caches.** Regenerate them with `bash evaluate_all.sh`.

## Code outside the current study

- Earlier adversarial (GAN) training and its checkpoints.
- Multitask centroid-regression models and GemNet variants.
- Earlier evaluation scripts that the `ce_*` modules replace.
- Literature-lookup, internal provenance checks, and figure-generation code.
