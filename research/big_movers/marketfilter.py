"""Which market filter works best for the candidate screen?

Usage: python research/big_movers/marketfilter.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR

The candidate screen (candidates.py) without its own market condition:
tradable + 9M EP in 20 sessions + ADR < 10% + (leader OR short >= 10% of
shares with RS >= 50). Each market filter ("gate") is evaluated on the
snapshot date; for every gate we compare the screen's results with the gate
open versus closed, over the next 10 sessions:
  trend_up    share that ran up 3+ ADRs (highest high)
  trend_down  share that fell 3+ ADRs (lowest low)
  hit10       share whose high reached +10%
  edge        trend_up - trend_down
Train = 2021-2024 (where a rule would be chosen), test = 2025-2026 (unseen).
A gate is only worth keeping if it helps in BOTH periods.

Gates (all from closes up to the snapshot date):
  spy200          SPY above its 200-day SMA (user's current rule)
  spy50_200       SPY above its 50- and 200-day SMA
  spy200_5d       SPY above its 200-day for 5+ closes in a row
  spy200_rising   SPY above a rising 200-day (vs 20 sessions earlier)
  qull            SPY, QQQ and ONEQ above their 10- and 20-day SMA
                  (user's Rotation sheet gate, Start!A3)
  qull_spy200     both of the user's rules
  breadth50       50%+ of the stock universe above its own 50-day SMA
  ftd             simplified IBD restart: a correction starts when SPY closes
                  7%+ below its 52-week closing high and below its 50-day;
                  it ends with a follow-through day (4th+ day of a rally
                  attempt, close +1.25% or more on higher volume, without
                  undercutting the attempt's low)
Uncertainty: block bootstrap over snapshot dates (blocks of 10 snapshot
dates), because market gates are date-level: the sample is the number of
days, not of stocks. Reported for period "all".
Writes marketfilter.json and marketfilter_now.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

CODE = open(os.path.abspath(__file__), encoding="utf-8").read()
TRAIN_END = "2024-12-31"
LABELS = {
    "spy200": "SPY above 200-day (your rule)",
    "spy50_200": "SPY above 50- and 200-day",
    "spy200_5d": "SPY above 200-day, 5+ days",
    "spy200_rising": "SPY above a rising 200-day",
    "qull": "Sheet gate: SPY, QQQ, ONEQ above 10/20-day",
    "qull_spy200": "Sheet gate + SPY above 200-day",
    "breadth50": "50%+ of stocks above their 50-day",
    "ftd": "No correction (follow-through day logic)",
}
HORIZON = 10


def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def above_10_20(s):
    return (s > sma(s, 10)) & (s > sma(s, 20))


def ftd_gate(close, volume, drawdown=0.07, min_day=4, min_gain=0.0125):
    """True when the market is NOT in a correction (simplified IBD logic)."""
    high_52 = close.rolling(252, min_periods=50).max()
    s50 = sma(close, 50)
    gate = pd.Series(True, index=close.index)
    in_corr, low, low_i = False, np.inf, 0
    c, v = close.to_numpy(), volume.to_numpy()
    for i in range(1, len(c)):
        if not in_corr:
            if c[i] <= high_52.iloc[i] * (1 - drawdown) and c[i] < s50.iloc[i]:
                in_corr, low, low_i = True, c[i], i
        else:
            if c[i] < low:                       # new low (or undercut): attempt restarts
                low, low_i = c[i], i
            elif (i - low_i >= min_day - 1 and c[i] / c[i - 1] - 1 >= min_gain and v[i] > v[i - 1]):
                in_corr = False                  # follow-through day
        gate.iloc[i] = not in_corr
    return gate


def gates(data_dir, uni):
    close = pd.read_parquet(f"{data_dir}/close.parquet")
    vol = pd.read_parquet(f"{data_dir}/volume.parquet")
    close = close[close.SPY.notna()]
    spy = close.SPY.astype("float64")
    g = {}
    s200 = sma(spy, 200)
    g["spy200"] = spy > s200
    g["spy50_200"] = (spy > s200) & (spy > sma(spy, 50))
    g["spy200_5d"] = g["spy200"].astype(int).rolling(5).sum().eq(5)
    g["spy200_rising"] = g["spy200"] & (s200 > s200.shift(20))
    have = [t for t in ("QQQ", "ONEQ") if t in close.columns]
    q = above_10_20(spy)
    for t in have:
        q &= above_10_20(close[t].astype("float64").ffill())
    g["qull"] = q
    g["qull_spy200"] = q & g["spy200"]
    stocks = close[[c for c in close.columns if c in set(uni)]].astype("float64")
    above = (stocks > stocks.rolling(50, min_periods=50).mean()).where(stocks.rolling(50, min_periods=50).mean().notna())
    g["breadth50"] = above.mean(axis=1) >= 0.5
    g["ftd"] = ftd_gate(spy, vol.SPY.reindex(spy.index).astype("float64"))
    frame = pd.DataFrame(g)
    frame.index = frame.index.astype("datetime64[ns]")
    return frame, ("QQQ" in have and "ONEQ" in have)


def outcomes(data_dir, snaps):
    close = pd.read_parquet(f"{data_dir}/close.parquet")
    close = close[close.SPY.notna()].astype("float64")
    high = pd.read_parquet(f"{data_dir}/high.parquet").reindex_like(close).astype("float64")
    low = pd.read_parquet(f"{data_dir}/low.parquet").reindex_like(close).astype("float64")
    dates = pd.DatetimeIndex(np.sort(snaps.date.unique()))
    pos = close.index.searchsorted(dates)
    ok = pos + HORIZON < len(close)
    pos, dates = pos[ok], dates[ok]
    with np.errstate(all="ignore"):
        hi = np.nanmax(np.stack([high.to_numpy()[pos + k] for k in range(1, HORIZON + 1)]), 0) / close.to_numpy()[pos] - 1
        lo = np.nanmin(np.stack([low.to_numpy()[pos + k] for k in range(1, HORIZON + 1)]), 0) / close.to_numpy()[pos] - 1
    out = pd.concat([pd.DataFrame(hi, index=dates, columns=close.columns).stack().rename("up"),
                     pd.DataFrame(lo, index=dates, columns=close.columns).stack().rename("down")], axis=1).reset_index()
    out.columns = ["date", "ticker", "up", "down"]
    out["date"] = out.date.astype("datetime64[ns]")
    return out


def screen(d):
    leader = ((d.rs_rating >= 90) & (d.dots_20 >= 1) & (d.pct_from_52w_high >= -0.15)
              & (d.above_50 == 1) & (d.sma50_rising == 1))
    short = (d.si_pct_shares_approx >= 0.10) & (d.rs_rating >= 50)
    return ((d.price >= 3) & (d.dollar_vol_50_m >= 3) & (d.ep9m_20 >= 1) & (d.adr_20 < 10)
            & (leader | short)).fillna(False)


def stats(x):
    if len(x) == 0:
        return {"n": 0, "dates": 0, "trend_up": None, "trend_down": None, "hit10": None, "edge": None}
    return {"n": int(len(x)), "dates": int(x.date.nunique()),
            "trend_up": float(x.tu.mean()), "trend_down": float(x.td.mean()),
            "hit10": float(x.h10.mean()), "edge": float(x.tu.mean() - x.td.mean())}


def bootstrap(d, g, reps=1000, block=10, seed=1):
    """Block bootstrap over dates: edge when open, and gain vs closed, per gate."""
    per = d.groupby("date").agg(n=("tu", "size"), tu=("tu", "sum"), td=("td", "sum")).join(g)
    P = per[["n", "tu", "td"]].to_numpy()
    rng = np.random.default_rng(seed)
    n = len(per)
    out = {}
    for name in g.columns:
        m = per[name].to_numpy().astype(bool)
        on_e, gain = [], []
        for _ in range(reps):
            starts = rng.integers(0, n - block, n // block + 1)
            idx = np.concatenate([np.arange(a, a + block) for a in starts])[:n]
            on, off = P[idx][m[idx]].sum(0), P[idx][~m[idx]].sum(0)
            e_on = (on[1] - on[2]) / on[0]
            e_off = (off[1] - off[2]) / off[0] if off[0] else np.nan
            on_e.append(e_on)
            gain.append(e_on - e_off)
        out[name] = {"on_edge_lo": float(np.nanpercentile(on_e, 2.5)), "on_edge_hi": float(np.nanpercentile(on_e, 97.5)),
                     "gain_lo": float(np.nanpercentile(gain, 2.5)), "gain_hi": float(np.nanpercentile(gain, 97.5)),
                     "p_gain_positive": float(np.mean(np.array(gain) > 0))}
    return out


def main(data_dir, snaps_path, out_dir):
    s = pd.read_parquet(snaps_path)
    s["date"] = s.date.astype("datetime64[ns]")
    uni = pd.read_parquet(f"{data_dir}/universe.parquet").ticker
    g, full_qull = gates(data_dir, uni)
    d = s[screen(s)].merge(outcomes(data_dir, s), on=["date", "ticker"]).dropna(subset=["up", "down", "adr_20"])
    adr = d.adr_20 / 100
    d["tu"] = (d.up >= 3 * adr).astype(float)
    d["td"] = (d.down <= -3 * adr).astype(float)
    d["h10"] = (d.up >= 0.10).astype(float)
    d = d.join(g, on="date")
    days = g.loc[g.index >= pd.Timestamp("2021-07-01")]
    boot = bootstrap(d, g)
    rows = []
    for order, name in enumerate(g.columns):
        for period, mask in [("train", d.date <= TRAIN_END), ("test", d.date > TRAIN_END), ("all", d.date.notna())]:
            x = d[mask]
            on, off = stats(x[x[name] == True]), stats(x[x[name] == False])
            pdays = days.loc[days.index <= TRAIN_END] if period == "train" else (
                days.loc[days.index > TRAIN_END] if period == "test" else days)
            rows.append({"key": f"{name}_{period}", "gate": name, "label": LABELS.get(name, name), "order": order, "period": period,
                         "share_days_open": float(pdays[name].mean()),
                         **{f"on_{k}": v for k, v in on.items()}, **{f"off_{k}": v for k, v in off.items()},
                         "edge_gain": (on["edge"] - off["edge"]) if on["edge"] is not None and off["edge"] is not None else None,
                         **(boot[name] if period == "all" else {})})
        base = stats(d)
    note = ("Candidate screen without its own market rule, 10 sessions after each snapshot. "
            "Train 2021-2024, test 2025-2026. " + ("" if full_qull else "QQQ/ONEQ missing: qull uses SPY only."))
    meta = [{"label": "marketfilter.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "research-data close/high/low/volume + snapshots (features.py, STEP from env)"},
            {"label": "Note", "value": note}]
    current = g.iloc[-1]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "marketfilter.json"), "w"))
    json.dump({"rows": [{"gate": k, "label": LABELS.get(k, k), "open": bool(v), "as_of": str(g.index[-1].date())} for k, v in current.items()],
               "meta": meta[:2] + [{"label": "Note", "value": "Gate states on the last date in the data."}]},
              open(os.path.join(out_dir, "marketfilter_now.json"), "w"))
    print(f"screen snapshots: {len(d):,}; base edge {base['edge']:.3f}; qull full: {full_qull}")
    print(pd.DataFrame(rows)[["gate", "period", "share_days_open", "on_n", "on_dates", "on_trend_up", "on_trend_down", "on_edge",
                              "off_n", "off_edge", "edge_gain"]].round(3).to_string(index=False))
    print("now:", current.to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:4])
