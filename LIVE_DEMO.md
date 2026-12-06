# Five-minute in-lab verification

**Minute 1 - Dataset integrity:** show `data/processed/data_manifest.json`. Explain source type, train/validation/test splits, label-date cutoffs, disjoint ticker groups and train-only scaler. 

**Minute 2 - Saved baselines:** open `saved_models/baselines/` and show `ann.pt`, `cnn.pt`, `lstm.pt`, `gru.pt`, plus `manifest.json` with hashes.

**Minutes 3-4 - Reload verification:** from project root run `python verify_reload.py`. Show each model's PASS and final `OVERALL: PASS`.

**Minute 5 - Benchmark evidence:** show `results/benchmark_metrics.csv`, `results/gap_analysis.csv`, `results/failure_diagnosis.txt`, and the PNGs in `results/plots/`.

State clearly whether the current run uses `synthetic_demo` data or genuine Yahoo Finance data. Do not present synthetic scores as market results.
