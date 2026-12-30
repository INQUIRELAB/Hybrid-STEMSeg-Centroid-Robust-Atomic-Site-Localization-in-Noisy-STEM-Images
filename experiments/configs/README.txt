JSON configs for training individual models.

  python -m gan_seg.train_benchmark --config experiments/configs/com/hybrid_nogan_sm_bfo_com_seed42.json

com/      Diagnostic 11/3 split (xy_COM) with the learning rate selected for each
          architecture. Checkpoints go to gan_seg/checkpoints_hpo_optimized/<model>/,
          where the evaluation modules look for them.
          hybrid_stemseg_* and hybrid_nogan_* describe the same model.

xy_atms/  Fixed-setting baselines on the individual-column target. These are run
          automatically by `python -m gan_seg.ce_update_alt_target_comparisons`.
          Use gan_seg.train_atomai_xy_atms for atomai_unet_seed42.json and
          gan_seg.train_atomsegnet_xy_atms for atomsegnet_unet_seed42.json.

Command-line flags override config values. Each run writes config.json,
train_log.jsonl, gan_seg_best.pt and gan_seg_last.pt to its output directory.
