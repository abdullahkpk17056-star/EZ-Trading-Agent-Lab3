"""Download genuine historical stock OHLCV data via Yahoo Finance.

Run this instead of generate_demo_data.py when internet access is available.
"""
import argparse
from datetime import date, timedelta
from pathlib import Path
import sys
import pandas as pd

from config import RAW_CSV, DATA_RAW, START_DATE, TRAIN_TICKERS, VAL_TICKERS, TEST_TICKERS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=(date.today() + timedelta(days=1)).isoformat())
    parser.add_argument("--output", default=str(RAW_CSV))
    args = parser.parse_args()
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SystemExit("Install the optional real-data dependency first: pip install yfinance") from exc

    tickers = TRAIN_TICKERS + VAL_TICKERS + TEST_TICKERS
    frames = []
    for ticker in tickers:
        print(f"Downloading {ticker}...")
        frame = yf.download(ticker, start=args.start, end=args.end, auto_adjust=True, progress=False, threads=False)
        if frame.empty:
            raise RuntimeError(f"No data received for {ticker}. Check internet/ticker/date range.")
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        frame = frame.reset_index()
        date_col = "Date" if "Date" in frame.columns else frame.columns[0]
        frame = frame.rename(columns={date_col: "Date"})
        required = ["Date", "Open", "High", "Low", "Close", "Volume"]
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"{ticker}: missing columns {missing}")
        frame = frame[required].copy()
        frame["Ticker"] = ticker
        frame["DataType"] = "yahoo_finance_auto_adjusted"
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    result["Date"] = pd.to_datetime(result["Date"], utc=True).dt.tz_convert(None)
    result = result.sort_values(["Ticker", "Date"]).drop_duplicates(["Ticker", "Date"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Saved {len(result):,} real Yahoo Finance rows to {output}")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        raise
