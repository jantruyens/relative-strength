"""1-hour bars for the candidate stocks (research/big_movers/tightentry_intraday.py).

Usage (GitHub Actions, big_movers_intraday.yml): python research/big_movers/fetch_intraday.py
Reads research/big_movers/intraday_tickers.txt (every ticker that passed the
candidate screen with SPY above its 200-day since 2024-12-10, plus SPY) and
downloads Yahoo's 60-minute bars for the last 730 days (Yahoo's limit),
regular session only. Writes research/big_movers/data_intraday/bars_1h.parquet
(long format: ts, ticker, open, high, low, close, volume).
"""
import os
import time

import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data_intraday")
BATCH = 40


def download(batch, attempt=1):
    try:
        df = yf.download(batch, period="730d", interval="60m", auto_adjust=False, prepost=False,
                         group_by="column", threads=True, progress=False, timeout=60)
    except Exception as exc:
        print(f"batch failed (attempt {attempt}): {exc}", flush=True)
        if attempt < 3:
            time.sleep(15 * attempt)
            return download(batch, attempt + 1)
        return None
    if df is None or df.empty:
        return None
    if not isinstance(df.columns, pd.MultiIndex):
        df.columns = pd.MultiIndex.from_product([df.columns, batch])
    return df


def main():
    tickers = [t.strip() for t in open(os.path.join(HERE, "intraday_tickers.txt")) if t.strip()]
    os.makedirs(OUT, exist_ok=True)
    parts, got = [], set()
    for i in range(0, len(tickers), BATCH):
        batch = tickers[i:i + BATCH]
        df = download(batch)
        if df is None:
            continue
        long = df[["Open", "High", "Low", "Close", "Volume"]].stack(level=1, future_stack=True).reset_index()
        long.columns = ["ts", "ticker", "open", "high", "low", "close", "volume"]
        long = long.dropna(subset=["high", "low"])
        got |= set(long.ticker)
        parts.append(long)
        print(f"{i + len(batch)}/{len(tickers)} tickers, {len(got)} with data", flush=True)
        time.sleep(2)
    bars = pd.concat(parts, ignore_index=True)
    bars["ts"] = pd.to_datetime(bars.ts, utc=True)
    bars.to_parquet(os.path.join(OUT, "bars_1h.parquet"), compression="zstd")
    print(f"{len(bars):,} bars, {bars.ticker.nunique()} tickers, {bars.ts.min()} .. {bars.ts.max()}")


if __name__ == "__main__":
    main()
