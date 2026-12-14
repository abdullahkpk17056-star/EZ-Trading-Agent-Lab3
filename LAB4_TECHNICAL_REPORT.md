# EZ Trading Agen — Lab Assignment 4 Technical Report

**Group members:** Abdullah, Billal, Owais, Ahmad  
**Project domain:** Stock-market next-session direction classification  
**Framework:** PyTorch  
**Dataset status:** `synthetic_demo` (explicitly not real exchange data)

## Abstract
Lab 4 extends the four Lab 3 baselines (ANN, 1D-CNN, LSTM and GRU) with a custom EZ-Hybrid Attention Network. The model combines parallel multi-scale temporal convolutions, a residual fusion path, a bidirectional GRU and temporal attention. Four controlled variants were trained with the same seed, data splits and Adam optimizer. All five models were evaluated on the original locked test split with a common multi-metric evaluator. A training-free `ModelPredictor` loads only the proposed checkpoint and saved scaler, and returns a direction, confidence, latency and feature/time-step explanation.

**Critical limitation:** the Lab 3 package marks the supplied dataset as `synthetic_demo`. Therefore, every metric in this report is a software/experimental result on synthetic demonstration data, not evidence of real-market predictive performance or trading profitability.

## 1. Lab 3 bottlenecks and design rationale
The Lab 3 gap/failure diagnosis reported:
- GRU was the strongest baseline by test positive-class F1 (0.5922) and accuracy (0.5603).
- CNN produced 358 false negatives, showing a low positive-class recall (0.2251).
- ANN produced 304 false positives.
- GRU had a negative train–test accuracy gap (-0.0279), while ANN had the largest positive gap (+0.0300).
- These results motivate a model that extracts multiple local time scales, models sequence context, and makes temporal weighting inspectable. They do not prove the proposed modules will improve performance; the ablation study tests that hypothesis.

## 2. Dataset and locked evaluation protocol
- Input sequence: 30 consecutive sessions × 9 engineered features.
- Features: `return_1d`, `return_5d`, `open_close_return`, `high_low_range`, `volume_change`, `sma_5_gap`, `sma_20_gap`, `volatility_10`, `rsi_14`.
- Target: next-session direction, `1=UP`, `0=DOWN_OR_FLAT`.
- Train: 9,192 sequences; validation: 464; held-out test: 946.
- Ticker groups: train AAPL/AMZN/GOOGL/MSFT; validation META/NVDA; test JPM/TSLA.
- Random seed: 42; Adam; learning rate 0.001; batch size 128.
- The Lab 3 train-fitted scaler and exact locked test sequence were reused. No refit was performed on validation/test.
- The supplied data manifest records `synthetic_demo`, disjoint ticker groups and train-only scaler fitting.

## 3. Proposed architecture
**Name:** EZ-Hybrid Attention Network.

### Layer-by-layer tensor shapes
| Stage | Operation | Output shape |
|---|---|---|
| Input | 30 time steps, 9 features | `(B,30,9)` |
| Layout | transpose for Conv1D | `(B,9,30)` |
| Branch 1 | Conv1D kernel 3, 24 channels | `(B,24,30)` |
| Branch 2 | Conv1D kernel 5, dilation 2, 24 channels | `(B,24,30)` |
| Multi-scale fusion | concatenate + 1×1 convolution | `(B,48,30)` |
| Residual path | 1×1 projection of input + add + norm + GELU | `(B,48,30)` |
| Sequence layout | transpose | `(B,30,48)` |
| Temporal encoder | BiGRU, 24 hidden units per direction | `(B,30,48)` |
| Attention | score each time step, softmax | `(B,30)` |
| Context | weighted temporal sum | `(B,48)` |
| Final representation | concatenate context and final BiGRU state | `(B,96)` |
| Classifier | Dense 64 → 24 → 1 | `(B,1)` |

**Structural enhancements:** (1) parallel multi-scale Conv1D branches with residual projection; (2) bidirectional GRU temporal encoding; (3) learned temporal attention. Focal loss is used as a training enhancement. The layer diagram is in `results/plots/lab4_architecture_diagram.png`.

## 4. Controlled ablation study
All four variants use the same train/validation/test arrays, random seed 42, Adam optimizer, learning rate 0.001 and batch size 128. Only the stated factor changes.

| Variant | Change from full model | Params | Accuracy | Precision | Recall | Macro-F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A — Full | Multi-scale + residual + BiGRU + attention + focal loss | 24,850 | 0.5539 | 0.5357 | 0.6494 | 0.5510 | 0.5815 | 0.5778 |
| B — No attention | Remove learned attention; use mean temporal pooling | 23,249 | 0.5465 | 0.5307 | 0.6169 | 0.5451 | 0.5809 | 0.5863 |
| C — No multi-scale | Replace parallel multi-scale block with single Conv1D | 22,066 | 0.5497 | 0.5315 | 0.6580 | 0.5458 | 0.5868 | 0.5738 |
| D — No focal loss | Replace focal loss with standard BCE | 24,850 | 0.5338 | 0.5188 | 0.6277 | 0.5309 | 0.5806 | 0.5833 |

The detailed CSV is `experiments/lab4_ablation_table.csv`; metric deltas against A are in `experiments/lab4_ablation_deltas.csv`; the delta plot is `results/plots/lab4_ablation_delta.png`.

**Interpretation:** On this run, removing attention reduced accuracy by about 0.74 percentage points and macro-F1 by about 0.59 points. Removing multi-scale convolution reduced accuracy by about 0.42 points and macro-F1 by about 0.53 points. Replacing focal loss with BCE reduced accuracy by about 1.01 points and macro-F1 by about 2.01 points. Ablation effects are modest and are measured only on this synthetic dataset.

## 5. Master comparison on identical held-out test set
All five models use the same 946 held-out sequences, threshold 0.5, and the common `src/metrics.py` evaluator. Latency is measured on CPU by the same evaluator during this comparison run.

| Category | Model name / 2024–26 related reference | Params (M) | Accuracy | Precision | Recall | Macro-F1 | ROC-AUC | PR-AUC | Latency (ms/sample) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1 | ANN (Lab 3; related review [1]) | 0.03072 | 0.5201 | 0.5065 | 0.6753 | 0.5106 | 0.5436 | 0.5400 | 0.0290 |
| Baseline 2 | 1D-CNN (Lab 3; related hybrid CNN study [4]) | 0.00690 | 0.5349 | 0.5591 | 0.2251 | 0.4836 | 0.5419 | 0.5384 | 0.1070 |
| Baseline 3 | LSTM (Lab 3; related review [1]) | 0.01253 | 0.5465 | 0.5347 | 0.5498 | 0.5465 | 0.5858 | 0.5769 | 0.1412 |
| Baseline 4 | GRU (Lab 3; CNN-Attention-GRU study [3]) | 0.00970 | **0.5603** | 0.5412 | **0.6537** | **0.5575** | **0.5873** | 0.5762 | 0.3350 |
| Proposed | EZ-Hybrid Attention (related CNN-BiGRU-Attention study [2]) | 0.02485 | 0.5539 | 0.5357 | 0.6494 | 0.5510 | 0.5815 | **0.5778** | 0.9110 |

The literature references in the table are related-work context, not citations for the source code of the Lab 3 baseline implementations. The proposed model has the highest PR-AUC in this run (0.5778), narrowly above GRU (0.5762), but it does **not** outperform GRU on accuracy, macro-F1 or ROC-AUC, and its measured CPU latency is higher. Thus, the strict requirement to outperform all four baselines or demonstrate a superior accuracy-to-latency trade-off is **not met by this experiment**. This result is reported honestly rather than claiming success. Further tuning and evaluation on genuine market data are needed.

Files: `experiments/master_comparison.csv`, `results/plots/lab4_roc_curves.png`, `results/plots/lab4_pr_curves.png`, `results/plots/lab4_all_confusion_matrices.png`, `results/plots/lab4_proposed_confusion_matrix.png`.

## 6. Five test failure cases
The five examples in `experiments/five_failure_cases.csv` include test index, ticker, feature/target dates, actual label, predicted label, predicted UP probability and the three strongest gradient-sensitivity features. The root-cause notes are diagnostic hypotheses (ambiguous/insufficient feature signals), not proven causal explanations. All five examples come from the locked test split.

## 7. Weight archiving and standalone inference
- Proposed checkpoint: `saved_models/proposed/best_model.pt`.
- Ablation checkpoints: `saved_models/ablations/`.
- Scaler copy for deployment: `saved_models/preprocessors/feature_scaler.joblib`.
- Hash and metadata: `saved_models/weights_manifest.json`.
- Inference module: `src/inference.py`, class `ModelPredictor`.
- `predict(raw_input)` expects a finite raw feature matrix of shape `(30,9)` in the documented feature order. It returns `prediction`, `confidence`, `probability_up`, `latency_ms`, and `explanation`.
- Explainability: temporal attention weights plus gradient-times-input attribution in inference; a SHAP GradientExplainer feature-importance plot is generated at `results/plots/lab4_shap_feature_importance.png`.
- Inference does not train a model or load a dataset. It loads only the saved checkpoint and saved scaler.

**Verification:** `python -m src.inference` and `python -m src.verify_inference` were run against `deployment/unseen_raw_sample.json`, a held-out test window converted back into raw feature units. The inference output was finite and returned a prediction and explanation.

## 8. Limitations and conclusion
1. The supplied dataset is synthetic; the project must not be presented as validated real stock prediction.
2. Proposed performance does not beat GRU on most main metrics and is slower on CPU.
3. The five error explanations identify influential input features, not causal market reasons.
4. No trading simulation, transaction costs, spread, slippage or portfolio risk evaluation is included.

The Lab 4 implementation, ablations, master comparison, failure-case inspection, SHAP plot, saved weights and training-free inference module are included. The performance gate remains an open limitation and should be addressed before claiming the proposed architecture is superior.

## 9. 2024–2026 literature references
1. Khemka, M., Haddad, K., Redwan, T., et al. (2026). “Machine learning in stock market forecasting: a comprehensive review.” *Discover Computing*, 29, 599. https://doi.org/10.1007/s10791-026-10491-5
2. Munthe, I. R., Rambe, B. H., & Munthe, S. R. (2026). “Forecasting IHSG Stock Prices Using an Attention-Based CNN-BiGRU Hybrid Deep Learning.” *Jurnal RESTI*, 10(1), 224–233. https://doi.org/10.29207/resti.v10i1.7064
3. Friday, I. K., Pati, S. P., Mishra, D., Mallick, P. K., & Kumar, S. (2025). “CAGTRADE: Predicting Stock Market Price Movement with a CNN-Attention-GRU Model.” *Asia-Pacific Financial Markets*. https://doi.org/10.1007/s10690-024-09463-w
4. Han, C., Guo, J., & Feng, X. (2026). “A Stock Market Price Prediction Model Integrating a CNN–Transformer Dual-Channel Dynamic Attention Architecture.” *Mathematics*, 14(16), 2888. https://doi.org/10.3390/math14162888

These publications motivate hybrid temporal convolution, recurrent sequence modeling and attention. They do not validate the results of this student project; project metrics are from the supplied synthetic demonstration dataset.
