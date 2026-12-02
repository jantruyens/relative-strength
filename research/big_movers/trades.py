"""Swing-trade outcomes per snapshot: does the target come before the stop?

Usage: python research/big_movers/trades.py DATA_DIR SNAPSHOTS_PARQUET OUT_PARQUET

For each snapshot (entry = snapshot close) and each target/stop pair, walk the
next HORIZON trading days:
  - stop hit when the day's low <= entry x (1 - stop)
  - target hit when the day's high >= entry x (1 + target)
  - both on the same day: counted as a stop (we can't know the order; conservative)
  - neither by the end: exit at the close of the last day
Fill prices: target at the target price. Stop at the stop price, unless the
day's high was already below it (gap through the stop): then at the day's
midpoint, a rough stand-in for the open, which we don't have.
Net return = gross return - COST (Belgian TOB 0.35% per side; commission and
FX not included).
"""
import sys

import numpy as np
import pandas as pd

HORIZON = 20
TARGETS = [0.05, 0.10, 0.20]
STOPS = [0.03, 0.05, 0.08]
COST = 0.007


def main(data_dir, snaps_path, out_path):
    close = pd.read_parquet(f"{data_dir}/close.parquet")
    high = pd.read_parquet(f"{data_dir}/high.parquet").reindex_like(close)
    low = pd.read_parquet(f"{data_dir}/low.parquet").reindex_like(close)
    snaps = pd.read_parquet(snaps_path, columns=["date", "ticker"])
    spy = close["SPY"]
    keep = spy.notna()
    close, high, low = close.loc[keep], high.loc[keep], low.loc[keep]

    dates = close.index
    dates_ns = dates.values.astype("datetime64[ns]")
    snap_dates = np.sort(snaps.date.unique()).astype("datetime64[ns]")
    pos = dates.searchsorted(snap_dates)
    pos = pos[pos + HORIZON < len(dates)]
    tickers = close.columns
    C, Hh, Ll = (f.to_numpy(dtype="float64") for f in (close, high, low))

    entry = C[pos]                                                    # (S, T)
    fwd_h = np.stack([Hh[pos + k] for k in range(1, HORIZON + 1)], axis=1) / entry[:, None, :]
    fwd_l = np.stack([Ll[pos + k] for k in range(1, HORIZON + 1)], axis=1) / entry[:, None, :]
    last = C[pos + HORIZON] / entry - 1

    out = {"date": np.repeat(dates_ns[pos], len(tickers)), "ticker": np.tile(tickers.to_numpy(), len(pos))}
    never = HORIZON + 1
    for s in STOPS:
        stop_hit = fwd_l <= 1 - s
        stop_day = np.where(stop_hit.any(1), stop_hit.argmax(1), never)
        gap = np.take_along_axis(fwd_h, np.minimum(stop_day, HORIZON - 1)[:, None, :], 1)[:, 0, :] < 1 - s
        mid = (np.take_along_axis(fwd_h, np.minimum(stop_day, HORIZON - 1)[:, None, :], 1)[:, 0, :]
               + np.take_along_axis(fwd_l, np.minimum(stop_day, HORIZON - 1)[:, None, :], 1)[:, 0, :]) / 2 - 1
        stop_ret = np.where(gap, mid, -s)
        for t in TARGETS:
            tgt_hit = fwd_h >= 1 + t
            tgt_day = np.where(tgt_hit.any(1), tgt_hit.argmax(1), never)
            win = tgt_day < stop_day                       # same day -> stop wins
            lose = stop_day <= tgt_day
            lose &= stop_day < never
            gross = np.where(win, t, np.where(lose, stop_ret, last))
            outcome = np.where(win, 1, np.where(lose, -1, 0)).astype("int8")
            valid = ~np.isnan(entry) & ~np.isnan(last)
            key = f"t{int(t * 100)}_s{int(s * 100)}"
            out[key + "_net"] = np.where(valid, gross - COST, np.nan).reshape(-1)
            out[key + "_out"] = np.where(valid, outcome, -9).reshape(-1)
            out[key + "_days"] = np.where(valid, np.minimum(np.minimum(tgt_day, stop_day), HORIZON), -1).reshape(-1)
    df = pd.DataFrame(out)
    first = next(c for c in df.columns if c.endswith("_out"))
    df = df[df[first] != -9]
    snaps["date"] = snaps.date.astype("datetime64[ns]")
    df = snaps.merge(df, on=["date", "ticker"], how="inner")
    df.to_parquet(out_path, compression="zstd")
    print(f"{len(df):,} snapshot trades")




# ── Report: per-screen results for the dashboard ────────────────────────────

def report(snaps_path, trades_path, out_dir, out_name="trades"):
    """python trades.py report SNAPSHOTS TRADES OUT_DIR [NAME] -> OUT_DIR/NAME.json"""
    import json
    import os
    t = pd.read_parquet(trades_path)
    s = pd.read_parquet(snaps_path)
    s["date"] = s.date.astype("datetime64[ns]")
    d = s.merge(t, on=["date", "ticker"])
    d = d[(d.price >= 3) & (d.dollar_vol_50_m >= 3)].copy()
    for c in ["above_50", "sma50_rising", "spy_above_200", "young"]:
        d[c] = d[c].astype(float)
    d["adr_q"] = pd.qcut(d.adr_20, 20, labels=False, duplicates="drop")
    d["px_b"] = pd.cut(d.price, [0, 5, 10, 20, 50, np.inf], labels=False)
    L = ((d.rs_rating >= 90) & (d.dots_20 >= 1) & (d.pct_from_52w_high >= -0.15)
         & (d.above_50 == 1) & (d.sma50_rising == 1))
    up = d.spy_above_200 == 1
    screens = [
        ("everyone", "All tradable stocks", d.price > 0),
        ("leader", "Leader", L),
        ("leader_up", "Leader, SPY above 200-day", L & up),
        ("leader_down", "Leader, SPY below 200-day", L & ~up),
        ("leader_ep_up", "Leader + 9M EP, SPY above 200-day", L & (d.ep9m_20 >= 1) & up),
        ("short10", "Short 10%+ of shares", d.si_pct_shares_approx >= 0.10),
        ("young", "Listed less than 1 year", d.young == 1),
    ]
    rng = np.random.default_rng(11)
    rows = []
    for t_ in TARGETS:
        for s_ in STOPS:
            k = f"t{int(t_ * 100)}_s{int(s_ * 100)}"
            cell = d.groupby(["adr_q", "px_b"])[k + "_net"].transform("mean")
            exc = d[k + "_net"] - cell
            for order, (key, name, mask) in enumerate(screens):
                m = mask.fillna(False)
                x = d[m]
                g = pd.DataFrame({"t": x.ticker, "e": exc[m]}).groupby("t").e.agg(["sum", "count"]).to_numpy()
                boot = [g[i].sum(0) for i in (rng.integers(0, len(g), len(g)) for _ in range(300))]
                ratios = [b[0] / b[1] for b in boot]
                rows.append({"key": f"{key}_{k}", "screen_key": key, "screen": name, "order": order,
                             "combo": k, "target": t_, "stop": s_, "n": int(len(x)),
                             "win_rate": float((x[k + "_out"] == 1).mean()),
                             "stop_rate": float((x[k + "_out"] == -1).mean()),
                             "stop_next_day": float(((x[k + "_out"] == -1) & (x[k + "_days"] == 0)).mean()),
                             "net": float(x[k + "_net"].mean()), "excess": float(exc[m].mean()),
                             "excess_lo": float(np.percentile(ratios, 2.5)),
                             "excess_hi": float(np.percentile(ratios, 97.5))})
    code = open(os.path.abspath(__file__), encoding="utf-8").read()
    meta = [{"label": "trades.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": "snapshots.parquet (features.py) + trades.parquet (trades.py), research-data built 2026-12-02"},
            {"label": "Note", "value": "Entry at the snapshot close; 20 trading days max; net of 0.7% TOB round trip. "
                                       "excess = mean net return minus stocks of the same volatility and price band."}]
    json.dump({"rows": rows, "meta": meta}, open(os.path.join(out_dir, out_name + ".json"), "w"))
    print(f"wrote {len(rows)} rows")


def _grid_from_env():
    """Optional override, e.g. TARGETS=0.04,0.10,0.20 STOPS=0.01 (the user's 1% stop)."""
    import os
    global TARGETS, STOPS
    if os.environ.get("TARGETS"):
        TARGETS = [float(v) for v in os.environ["TARGETS"].split(",")]
    if os.environ.get("STOPS"):
        STOPS = [float(v) for v in os.environ["STOPS"].split(",")]


if __name__ == "__main__":
    _grid_from_env()
    if sys.argv[1] == "report":
        report(*sys.argv[2:6])
    else:
        main(*sys.argv[1:4])
