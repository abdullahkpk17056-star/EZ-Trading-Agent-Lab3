"""Feature engineering, leakage-aware split checks and locked test index creation."""
import hashlib, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config import (FEATURES, DATA_PROCESSED, PROCESSED_NPZ, RAW_CSV, SCALER_PATH,
                    SEQUENCE_LENGTH, TRAIN_TICKERS, TRAIN_END, VAL_TICKERS,
                    VAL_START, VAL_END, TEST_TICKERS, TEST_START, DATA_MANIFEST)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def add_features(g):
    g = g.sort_values("Date").copy()
    close = g.Close.astype(float); op = g.Open.astype(float)
    high = g.High.astype(float); low = g.Low.astype(float); vol = g.Volume.astype(float)
    r = close.pct_change()
    g["return_1d"] = r
    g["return_5d"] = close.pct_change(5)
    g["open_close_return"] = close / op - 1.0
    g["high_low_range"] = (high - low) / close.replace(0, np.nan)
    g["volume_change"] = vol.pct_change().replace([np.inf, -np.inf], np.nan)
    g["sma_5_gap"] = close / close.rolling(5).mean() - 1.0
    g["sma_20_gap"] = close / close.rolling(20).mean() - 1.0
    g["volatility_10"] = r.rolling(10).std()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    g["rsi_14"] = 100 - 100 / (1 + rs)
    next_close = close.shift(-1)
    g["target_date"] = g.Date.shift(-1)
    g["target"] = np.where(next_close.notna(), (next_close > close).astype(float), np.nan)
    return g.replace([np.inf, -np.inf], np.nan)


def select_splits(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df.Date, utc=True).dt.tz_convert(None)
    df["target_date"] = pd.to_datetime(df.target_date, utc=True).dt.tz_convert(None)
    train = df[df.Ticker.isin(TRAIN_TICKERS) & (df.Date <= TRAIN_END) & (df.target_date <= TRAIN_END)].copy()
    val = df[df.Ticker.isin(VAL_TICKERS) & (df.Date >= VAL_START) & (df.Date <= VAL_END) & (df.target_date <= VAL_END)].copy()
    test = df[df.Ticker.isin(TEST_TICKERS) & (df.Date >= TEST_START) & df.target_date.notna()].copy()
    parts = {"train": train, "validation": val, "test": test}
    for name, part in parts.items():
        if part.empty:
            raise ValueError(f"{name} split is empty; check dates, tickers and source data.")
    return parts


def sequence_split(frame, scaler):
    xs, ys, rows = [], [], []
    for ticker, g in frame.groupby("Ticker", sort=True):
        g = g.sort_values("Date").reset_index(drop=True)
        features = scaler.transform(g[FEATURES].astype(float))
        labels = g.target.astype(int).to_numpy()
        for end in range(SEQUENCE_LENGTH - 1, len(g)):
            start = end - SEQUENCE_LENGTH + 1
            xs.append(features[start:end+1])
            ys.append(labels[end])
            rows.append({"ticker": ticker, "feature_date": g.loc[end, "Date"].strftime("%Y-%m-%d"),
                         "target_date": g.loc[end, "target_date"].strftime("%Y-%m-%d"), "target": int(labels[end])})
    if not xs:
        raise ValueError("Not enough rows to create 30-day sequences for this split.")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), pd.DataFrame(rows)


def main():
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Missing {RAW_CSV}. Run generate_demo_data.py or download_data.py first.")
    raw = pd.read_csv(RAW_CSV, parse_dates=["Date"])
    required = {"Date", "Ticker", "Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Dataset missing columns: {sorted(required - set(raw.columns))}")
    if raw[list(required - {"Date", "Ticker"})].isna().any().any():
        raise ValueError("Raw numeric OHLCV columns contain missing values.")
    engineered = pd.concat([add_features(g) for _, g in raw.groupby("Ticker")], ignore_index=True)
    engineered = engineered.dropna(subset=FEATURES + ["target"]).copy()
    splits = select_splits(engineered)

    # Fit StandardScaler on training rows only. Validation/test never fit preprocessing.
    scaler = StandardScaler().fit(splits["train"][FEATURES].astype(float))
    joblib.dump(scaler, SCALER_PATH)
    arrays = {}; index_frames = {}
    for name, part in splits.items():
        x, y, idx = sequence_split(part, scaler)
        arrays[f"X_{name}"] = x; arrays[f"y_{name}"] = y; index_frames[name] = idx
        if x.shape[1:] != (SEQUENCE_LENGTH, len(FEATURES)) or len(x) != len(y):
            raise AssertionError(f"Invalid tensor shape in {name}")
    np.savez_compressed(PROCESSED_NPZ, **arrays)
    index_frames["test"].to_csv(DATA_PROCESSED / "locked_test_indices.csv", index=False)

    symbol_sets = {n: set(p.Ticker.unique()) for n, p in splits.items()}
    overlap = {
        "train_validation": sorted(symbol_sets["train"] & symbol_sets["validation"]),
        "train_test": sorted(symbol_sets["train"] & symbol_sets["test"]),
        "validation_test": sorted(symbol_sets["validation"] & symbol_sets["test"]),
    }
    if any(overlap.values()):
        raise AssertionError(f"Ticker overlap / domain leakage found: {overlap}")
    if not (splits["train"].target_date <= TRAIN_END).all(): raise AssertionError("Train target dates cross cutoff")
    if not (splits["validation"].target_date <= VAL_END).all(): raise AssertionError("Validation target dates cross cutoff")

    source_types = sorted(raw["DataType"].dropna().astype(str).unique().tolist()) if "DataType" in raw else ["unspecified"]
    manifest = {
        "project": "EZ Trading Agen", "dataset_type": source_types,
        "raw_file": "data/raw/market_data.csv", "raw_sha256": sha256_file(RAW_CSV),
        "target": "Next-session direction: 1=UP, 0=DOWN_OR_FLAT",
        "features": FEATURES, "sequence_length": SEQUENCE_LENGTH,
        "scaler_fit_on": "train split only", "scaler_sha256": sha256_file(SCALER_PATH),
        "test_indices_sha256": sha256_file(DATA_PROCESSED / "locked_test_indices.csv"),
        "label_date_checked": True, "shuffle_before_split": False,
        "ticker_overlap_check": overlap,
        "splits": {name: {"rows": int(len(part)), "samples": int(len(index_frames[name])),
                           "tickers": sorted(part.Ticker.unique().tolist()),
                           "date_min": str(part.Date.min().date()), "date_max": str(part.Date.max().date()),
                           "positive_rate": float(part.target.mean())}
                   for name, part in splits.items()},
        "integrity_checks": {"required_columns_present": True, "raw_numeric_missing_values": 0,
                             "ticker_domains_disjoint": not any(overlap.values()),
                             "train_label_cutoff_valid": True, "validation_label_cutoff_valid": True,
                             "scaler_train_only": True}
    }
    DATA_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Prepared dataset:")
    for n in ["train", "validation", "test"]:
        print(f"  {n:10s} X={arrays['X_'+n].shape} y={arrays['y_'+n].shape}")
    print("Ticker overlap:", overlap)
    print("Dataset type:", source_types)

if __name__ == "__main__": main()
