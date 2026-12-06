# Google Colab run instructions

1. Upload/extract the project folder in Colab.
2. Change directory into `EZ_Trading_Agent_FINAL`.
3. Install dependencies with `pip install -r requirements.txt`.
4. For an offline-style pipeline check run `python run_all.py --mode synthetic`.
5. For the actual stock dataset run `python run_all.py --mode real` (Colab internet and yfinance access required).
6. The final line must be `OVERALL: PASS` after `verify_reload.py`.
7. Before submission with genuine market data, replace the draft report's synthetic-demo metrics and plots with fresh outputs from the real-data run.

The report and results generated from `--mode synthetic` must be identified as synthetic. They are not a substitute for the real market experiment unless your instructor explicitly approves a synthetic dataset.
