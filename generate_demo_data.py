"""Create deterministic synthetic OHLCV data for a full offline pipeline smoke-test.

IMPORTANT: this is artificial data used to test code execution, not real market history.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from config import RAW_CSV, DATA_RAW, START_DATE, TRAIN_TICKERS, VAL_TICKERS, TEST_TICKERS


def generate_one(ticker: str, dates: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    # Persistent latent market state creates learnable serial structure without
    # pretending to reproduce actual market prices.
    latent = np.zeros(n, dtype=float)
    shocks = rng.normal(0.0, 0.42, n)
    for i in range(1, n):
        latent[i] = 0.82 * latent[i - 1] + shocks[i]
    eps = rng.normal(0.0, 1.0, n)
    log_returns = 0.00015 + 0.0020 * latent + 0.0060 * eps
    log_returns = np.clip(log_returns, -0.08, 0.08)

    base = float(rng.uniform(35, 220))
    close = base * np.exp(np.cumsum(log_returns))
    overnight = rng.normal(0.0, 0.0018, n)
    open_price = np.r_[base, close[:-1]] * np.exp(overnight)
    wick = np.abs(rng.normal(0.0045, 0.002, n))
    high = np.maximum(open_price, close) * (1.0 + wick)
    low = np.minimum(open_price, close) * (1.0 - wick)
    base_volume = float(rng.uniform(1.5e6, 8e7))
    volume_noise = rng.normal(0.0, 0.18, n)
    volume = base_volume * np.exp(0.15 * np.abs(eps) + volume_noise)

    frame = pd.DataFrame({
        "Date": dates,
        "Ticker": ticker,
        "Open": open_price,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": np.maximum(volume, 1000).astype(np.int64),
        "DataType": "synthetic_demo",
    })
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(RAW_CSV))
    parser.add_argument("--end", default="2026-12-04")
    args = parser.parse_args()
    dates = pd.bdate_range(START_DATE, args.end)
    tickers = TRAIN_TICKERS + VAL_TICKERS + TEST_TICKERS
    frames = [generate_one(t, dates, 700 + i * 19) for i, t in enumerate(tickers)]
    data = pd.concat(frames, ignore_index=True).sort_values(["Ticker", "Date"])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    print(f"Generated {len(data):,} synthetic OHLCV rows for {len(tickers)} tickers: {path}")
    print("DATA TYPE: synthetic_demo (NOT genuine exchange data)")

if __name__ == "__main__":
    main()
