"""Entry zone: does sitting near the 21-day EMA or 8-week EMA improve a leader's odds?

Usage: python research/big_movers/pullbacks.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR
(SNAPSHOTS from features.py with STEP=2.)

Distance to each EMA is measured in the stock's own ADR, so "near" means the
same thing for a quiet and a wild stock, and an undercut is allowed:
  dist = (close / EMA - 1) / (ADR20 / 100)
  extended > +3 ADR | above +1..+3 | near above 0..+1 | slight undercut -1..0 |
  deeper undercut < -1
Shakeout = the day's low went below the EMA but the close finished above it.
8-week EMA: weekly closes (Friday), span 8; the current week uses today's
close as its provisional weekly close, so it matches what a chart shows that
day and uses no future data.
Groups: leaders (RS 90+, blue dot in 20 sessions, within 15% of the 52-week
high, above a rising 50-day) and RS 80+ stocks above a rising 50-day.
Outcome: 3-ADR runs up / down within 10 sessions vs volatility-matched
stocks (as excursion.py), also split train 2021-24 / test 2025-26. 95%
intervals: bootstrap over tickers.
Writes pullbacks.json.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from marketfilter import outcomes  # noqa: E402

CODE = open(os.path.abspath(__file__), encoding="utf-8").read()
TRAIN_END = "2024-12-31"
BINS = [-np.inf, -1, 0, 1, 3, np.inf]
NAMES = ["Deeper undercut (more than 1 ADR below)", "Slight undercut (0-1 ADR below)",
         "Near, just above (0-1 ADR)", "Above (1-3 ADR)", "Extended (3+ ADR above)"]


def ema_frames(data_dir, tickers, dates):
    close = pd.read_parquet(f"{data_dir}/close.parquet")
    close = close[close.SPY.notna()]
    low = pd.read_parquet(f"{data_dir}/low.parquet").reindex_like(close)
    cols = [t for t in tickers if t in close.columns]
    c, l = close[cols].astype("float64"), low[cols].astype("float64")
    ema21 = c.ewm(span=21, adjust=False, min_periods=21).mean()
    # 8-week EMA: completed weeks' EMA, then today's close as the provisional weekly close.
    week = c.index.to_period("W-FRI")
    weekly = c.groupby(week).last()
    wema = weekly.ewm(span=8, adjust=False, min_periods=8).mean()
    prev_wema = wema.shift(1).reindex(week).set_axis(c.index)
    alpha = 2 / 9
    ema8w = alpha * c + (1 - alpha) * prev_wema
    out = {}
    for name, ema in (("e21", ema21), ("e8w", ema8w)):
        out[name] = ema.reindex(dates)
        out[name + "_rising"] = (ema > ema.shift(10)).reindex(dates)
        out[name + "_shake"] = ((l < ema) & (c > ema)).reindex(dates)
    frames = []
    for name, f in out.items():
        x = f.stack().rename(name)
        frames.append(x)
    df = pd.concat(frames, axis=1).reset_index()
    df.columns = ["date", "ticker"] + list(out)
    df["date"] = df.date.astype("datetime64[ns]")
    return df


def ticker_boot(x, reps=400, seed=5):
    a = x.groupby("ticker")[["tu", "e_tu", "td", "e_td"]].sum().to_numpy()
    if len(a) < 20:
        return [np.nan] * 4
    rng = np.random.default_rng(seed)
    b = np.array([a[rng.integers(0, len(a), len(a))].sum(0) for _ in range(reps)])
    return [np.percentile(b[:, 0] / b[:, 1], 2.5), np.percentile(b[:, 0] / b[:, 1], 97.5),
            np.percentile(b[:, 2] / b[:, 3], 2.5), np.percentile(b[:, 2] / b[:, 3], 97.5)]


def main(data_dir, snaps_path, out_dir):
    s = pd.read_parquet(snaps_path)
    s["date"] = s.date.astype("datetime64[ns]")
    t = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3)].copy()
    t = t.merge(outcomes(data_dir, t), on=["date", "ticker"]).dropna(subset=["up", "down", "adr_20"])
    t = t.merge(ema_frames(data_dir, t.ticker.unique(), pd.DatetimeIndex(np.sort(t.date.unique()))),
                on=["date", "ticker"], how="left")
    for c in ["above_50", "sma50_rising", "spy_above_200"]:
        t[c] = t[c].astype(float)
    adr = t.adr_20 / 100
    t["tu"] = (t.up >= 3 * adr).astype(float)
    t["td"] = (t.down <= -3 * adr).astype(float)
    t["adr_q"] = pd.qcut(t.adr_20, 20, labels=False, duplicates="drop")
    t["px_b"] = pd.cut(t.price, [0, 5, 10, 20, 50, np.inf], labels=False)
    cell = t.groupby(["adr_q", "px_b"])
    t["e_tu"] = cell.tu.transform("mean")
    t["e_td"] = cell.td.transform("mean")
    for e in ("e21", "e8w"):
        t["d_" + e] = (t.close_adj / t[e] - 1) / adr
        t["z_" + e] = pd.cut(t["d_" + e], BINS, labels=NAMES)

    leader = ((t.rs_rating >= 90) & (t.dots_20 >= 1) & (t.pct_from_52w_high >= -0.15)
              & (t.above_50 == 1) & (t.sma50_rising == 1))
    strong = (t.rs_rating >= 80) & (t.above_50 == 1) & (t.sma50_rising == 1)
    near21 = t.d_e21.between(-1, 1)
    near8 = t.d_e8w.between(-1, 1)
    rows = []

    def add(group, name, mask, ema=""):
        x = t[mask.fillna(False)]
        if len(x) < 150:
            return
        row = {"key": re.sub(r"[^a-z0-9]+", "_", f"{group} {name}".lower().replace("+", " plus ")).strip("_"),
               "order": len(rows), "group": group, "trait": name, "ema": ema, "n": int(len(x)),
               "tickers": int(x.ticker.nunique()), "trend_up_raw": float(x.tu.mean()), "trend_down_raw": float(x.td.mean())}
        for period, pm in [("", x.date.notna()), ("_train", x.date <= TRAIN_END), ("_test", x.date > TRAIN_END)]:
            y = x[pm]
            row["up_adj" + period] = float(y.tu.sum() / y.e_tu.sum()) if len(y) else None
            row["down_adj" + period] = float(y.td.sum() / y.e_td.sum()) if len(y) else None
        row["up_lo"], row["up_hi"], row["down_lo"], row["down_hi"] = ticker_boot(x)
        rows.append(row)

    for label, base in (("Leaders", leader), ("RS 80+ uptrend", strong)):
        add(label, "All", base)
        for e, ename in (("e21", "21-day EMA"), ("e8w", "8-week EMA")):
            for z in NAMES:
                add(label, f"{ename}: {z}", base & (t["z_" + e] == z), ename)
            add(label, f"{ename}: shakeout (low below, close above)", base & t[e + "_shake"].astype(bool), ename)
        add(label, "Near 21-day or 8-week EMA (within 1 ADR, either side)", base & (near21 | near8))
        add(label, "Near an EMA + volume dry-up (5-day < 0.7x 50-day)", base & (near21 | near8) & (t.vol_ratio_5_50 < 0.7))
        add(label, "Near an EMA + SPY above 200-day", base & (near21 | near8) & (t.spy_above_200 == 1))
        add(label, "Extended 3+ ADR above 21-day + SPY above 200-day", base & (t.d_e21 > 3) & (t.spy_above_200 == 1))

    meta = [{"label": "pullbacks.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "snapshots every 2 sessions (features.py STEP=2) + research-data closes/lows, built 2026-12-03"},
            {"label": "Note", "value": "up_adj/down_adj = 3-ADR runs up/down within 10 sessions vs volatility-matched stocks. "
                                       "Distance to EMA in ADR units; undercuts allowed."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "pullbacks.json"), "w"))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows)[["group", "trait", "n", "tickers", "trend_up_raw", "up_adj", "up_lo", "up_hi", "down_adj",
                              "up_adj_train", "up_adj_test", "down_adj_train", "down_adj_test"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
