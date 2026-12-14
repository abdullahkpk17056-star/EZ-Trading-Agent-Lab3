# EZ Trading Agen — Lab Assignment 4

Group: Abdullah, Billal, Owais, Ahmad

## What is included
- `src/proposed_model.py`: custom multi-scale residual CNN + BiGRU + temporal attention architecture.
- `src/train_proposed.py`: deterministic training utility for a proposed variant.
- `src/ablation_study.py`: four controlled runs (full, no attention, no multi-scale, no focal loss).
- `src/compare_models.py`: evaluates four saved Lab 3 baselines and proposed model on the same locked Lab 3 test set.
- `src/inference.py`: training-free `ModelPredictor` class; reads only the proposed weights and saved scaler.
- `src/explainability.py`: SHAP GradientExplainer feature-importance plot.
- `src/verify_inference.py`: standalone inference check on a held-out raw sample.
- `experiments/`: ablation table/deltas, master comparison, five failure cases, SHAP values.
- `saved_models/proposed/`, `saved_models/ablations/`, `saved_models/preprocessors/`, `saved_models/weights_manifest.json`.
- `results/plots/`: architecture, ablation, confusion matrices, ROC/PR and SHAP plots.
- `LAB4_TECHNICAL_REPORT.pdf` and `.docx`: submission report.

## Setup
```bash
pip install -r requirements.txt
```
Run commands from the project root (the directory containing this README).

## Reproduce Lab 4
```bash
python -m src.ablation_study
python -m src.compare_models
python -m src.explainability
python -m src.inference
python -m src.verify_inference
```
The ablation script trains only the four Lab 4 variants. It does not retrain the Lab 3 baselines. The comparison script loads the four Lab 3 checkpoint files and the proposed checkpoint.

## Inference contract
`ModelPredictor.predict(raw_input)` expects a finite NumPy-compatible array with shape `(30, 9)`, in this feature order:
1. return_1d
2. return_5d
3. open_close_return
4. high_low_range
5. volume_change
6. sma_5_gap
7. sma_20_gap
8. volatility_10
9. rsi_14

Values must be raw engineered features before standard scaling. The predictor applies the serialized train-fitted scaler. It returns prediction, confidence, probability_up, latency_ms and explanation.

## Important experimental limitation
The inherited Lab 3 manifest labels the data `synthetic_demo`. The metrics in this package are measured results on that synthetic demonstration data, not genuine market performance. The custom model did not beat GRU on accuracy, macro-F1 or ROC-AUC and had higher CPU latency in this run. Its PR-AUC was narrowly higher. This limitation is disclosed in the technical report; do not claim the model is superior or profitable.
