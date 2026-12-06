# EZ TRADING AGEN - Lab Assignment 3

**Group members:** Abdullah, Billal, Owais, Ahmad  
**Project task used in this implementation:** next-session stock-direction classification (`1 = UP`, `0 = DOWN/FLAT`).

> The provided rubric image does not specify the exchange, dataset, prediction horizon, or model family. This repository therefore documents the assumptions above. Confirm them against the full course brief before treating the experiment as final.

## Start here

The four-page report is provided as `EZ_Trading_Agent_Lab3_Technical_Report.pdf` and editable `EZ_Trading_Agent_Lab3_Technical_Report.docx`. A Colab notebook is included as `EZ_Trading_Agent_Lab3_Colab_Run.ipynb`. See `RUN_STATUS.md` for the exact executed run and its limitations.

1. Extract this folder.
2. Use Python 3.10-3.12. Create and activate a virtual environment.
3. Install dependencies: `pip install -r requirements.txt`
4. Run the offline smoke test: `python run_all.py --mode synthetic`
5. Inspect `results/benchmark_metrics.csv`, `results/plots/`, `data/processed/data_manifest.json`, `saved_models/baselines/manifest.json`.

### Important about the provided run

The default mode generates **synthetic demonstration OHLCV data**. It is included so you can run the complete code, train all four models, generate charts/metrics, save weights and prove that reloading works even on a computer without market-data access. Synthetic results are software-pipeline evidence only. They are not real stock-market results and must not be presented as such.

## Run with genuine market data

When internet access is available (for example Google Colab), run:

```bash
python download_data.py
python prepare_data.py
python train.py
python benchmark.py
python verify_reload.py
```

`download_data.py` uses Yahoo Finance daily adjusted OHLCV history (AAPL, MSFT, AMZN, GOOGL, NVDA, META, TSLA, JPM). For a final report, use the genuine market dataset downloaded by this script and rerun the whole pipeline. The dataset source, file hash, ticker/date ranges and split checks are written into `data/processed/data_manifest.json`.

## Models and comparison

- **ANN/MLP:** flattened 30 x 9 input and dense layers.
- **1D-CNN:** temporal convolution layers for local time-window patterns.
- **LSTM:** recurrent baseline with memory gates.
- **GRU:** recurrent baseline with update/reset gates.

All four models use the same chronological/domain split, feature set, class-weight calculation, validation rule and held-out test samples. The common benchmark reports Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Log Loss and batch-size-one inference latency. It also creates confusion matrices, ROC curves, training curves, metric comparison and generalization-gap plots.

## Data integrity and leakage controls

- Technical features use current and earlier observations only.
- The next-session label is stored with its own `target_date`.
- Train and validation samples are rejected if their label date crosses the split cutoff.
- Train, validation and test use disjoint ticker groups in this teaching design.
- StandardScaler is fitted only on the training split.
- Data order is not shuffled before split construction.
- Exact test sample identities are stored in `data/processed/locked_test_indices.csv`.
- SHA-256 hashes are stored for raw data, scaler and saved model weights.

## Repository contents

```text
config.py, generate_demo_data.py, download_data.py, prepare_data.py
models.py, train.py, metrics.py, benchmark.py, verify_reload.py, run_all.py
 data/raw/market_data.csv
 data/processed/prepared_data.npz, feature_scaler.joblib,
                       data_manifest.json, locked_test_indices.csv
 saved_models/baselines/*.pt, manifest.json
 results/benchmark_metrics.csv, gap_analysis.csv, failure_diagnosis.txt
 results/histories/*.csv, results/plots/*.png
```

## Live five-minute verification plan

1. Open the data manifest and show the dataset type, feature set, train-only scaler, date cutoffs and ticker overlap checks.
2. Show the four `.pt` checkpoints and the model manifest with their SHA-256 hashes.
3. Run `python verify_reload.py`. Each model must print `PASS`, ending with `OVERALL: PASS`.
4. Open the benchmark CSV and generated plots; explain the gap analysis and false-positive/false-negative counts.

## GitHub requirement

This delivered folder includes a local Git repository and local tag `v0.1-lab3`. The remote still must be the group-owned GitHub repository. To publish it, create/use your group repository, then replace the placeholder below with its URL and run:

```bash
git remote add origin https://github.com/YOUR-GROUP/YOUR-REPOSITORY.git
git branch -M main
git push -u origin main
git push origin v0.1-lab3
```

Replace the placeholder URL with the group's actual repository URL. Do not claim the tag was pushed until GitHub shows it.

## Academic and financial limitations

A next-day direction classifier is an academic prototype, not an automated brokerage system or a reliable trading signal. It does not model transaction fees, bid-ask spread, slippage, market impact, position sizing, or portfolio risk. Model scores from synthetic data are only for code validation. Only results from an identified genuine dataset can support market-performance claims.
