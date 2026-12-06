from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "saved_models" / "baselines"
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
HISTORIES = RESULTS / "histories"
RAW_CSV = DATA_RAW / "market_data.csv"
PROCESSED_NPZ = DATA_PROCESSED / "prepared_data.npz"
SCALER_PATH = DATA_PROCESSED / "feature_scaler.joblib"
DATA_MANIFEST = DATA_PROCESSED / "data_manifest.json"
MODEL_MANIFEST = MODEL_DIR / "manifest.json"

# Example stock universe. The rubric did not specify a market or ticker list.
TRAIN_TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL"]
VAL_TICKERS = ["NVDA", "META"]
TEST_TICKERS = ["TSLA", "JPM"]
START_DATE = "2015-01-01"
TRAIN_END = "2023-12-31"
VAL_START = "2024-01-01"
VAL_END = "2024-12-31"
TEST_START = "2025-01-01"

FEATURES = [
    "return_1d", "return_5d", "open_close_return", "high_low_range",
    "volume_change", "sma_5_gap", "sma_20_gap", "volatility_10", "rsi_14"
]
SEQUENCE_LENGTH = 30
RANDOM_SEED = 42
EPOCHS = 12
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 4
DEVICE = "cpu"  # deterministic and compatible with a standard student laptop
