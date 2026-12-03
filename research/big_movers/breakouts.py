"""Breakout vs pullback vs early pivot (Ross Haber, "Does buying breakouts still work?").

Usage: python research/big_movers/breakouts.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR
(SNAPSHOTS from features.py with STEP=2.)

Three entry types, judged at the close of the signal day, on tradable stocks
with RS 80+ (strength first, as Haber says), no future data:
  Classic breakout  close above the highest high of the prior 50 sessions,
                    volume >= 1.4x its 50-day average, base no deeper than
                    35% (prior 50-session high vs low), within 15% of the
                    52-week high. Stop: low of the breakout day.
  Pullback to       above a rising 50-day SMA, close within 1 ADR of the
  support           21-day EMA (undercut allowed), at least 3 ADR below the
                    10-day high (it actually pulled back), 5-day volume below
                    0.8x the 50-day (dry-up). Stop: lowest low of the last
                    3 sessions.
  Early pivot       25-50% below the 52-week high (lower half of the base),
                    above the 50-day SMA, 150-day flat or rising (Stage 1 to
                    2), close above the prior 10-session high after a tight
                    10-session range (<= 3 ADR). Stop: low of that 10-session
                    range.
Outcomes:
  vs volatility-matched tradable stocks (20 ADR quantiles x 5 price bands):
  3-ADR runs up / down within 10 sessions, +50% / -30% within 40 sessions.
  Trade view (entry at the signal close, daily bars, same-day high and stop
  count as a stop, a day entirely below the stop fills mid-range, as in trades.py): stop distance,
  share stopped the next session, share reaching +2R before the stop within
  20 sessions, and average R of a 3R-target / stop / exit-at-day-20 trade,
  before and after 0.7% Belgian TOB round trip.
Train 2021-24 / test 2025-26; 95% intervals by ticker bootstrap.
Writes breakouts.json.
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
TOB = 0.007
DAYS = 20
COLS = ["date", "ticker", "price", "dollar_vol_50_m", "adr_20", "rs_rating", "pct_from_52w_high",
        "spy_above_200", "winner", "loser"]


def signal_frames(data_dir, tickers, dates):
    rd = lambda n: pd.read_parquet(f"{data_dir}/{n}.parquet")  # noqa: E731
    close = rd("close")
    close = close[close.SPY.notna()]
    cols = [t for t in tickers if t in close.columns]
    c = close[cols].astype("float64")
    h = rd("high").reindex_like(close)[cols].astype("float64")
    lo = rd("low").reindex_like(close)[cols].astype("float64")
    v = rd("volume").reindex_like(close)[cols].astype("float64")
    adr = ((h / lo).rolling(20).mean() - 1)
    sma50 = c.rolling(50).mean()
    sma150 = c.rolling(150).mean()
    ema21 = c.ewm(span=21, adjust=False, min_periods=21).mean()
    v50 = v.rolling(50).mean()
    hh50 = h.shift(1).rolling(50).max()
    ll50 = lo.shift(1).rolling(50).min()
    hh10 = h.shift(1).rolling(10).max()
    ll10 = lo.shift(1).rolling(10).min()
    high10 = h.rolling(10).max()
    breakout = ((c > hh50) & (v >= 1.4 * v50) & (ll50 / hh50 >= 0.65))
    breakout_novol = (c > hh50) & (ll50 / hh50 >= 0.65)
    pullback = ((c > sma50) & (sma50 > sma50.shift(10)) & ((c / ema21 - 1).abs() <= adr)
                & (high10 / c - 1 >= 3 * adr) & (v.rolling(5).mean() < 0.8 * v50))
    early = ((c > sma50) & (sma150 >= sma150.shift(20) * 0.995) & (c > hh10)
             & ((hh10 / ll10 - 1) <= 3 * adr))
    stop_bo = lo
    stop_pb = lo.rolling(3).min()
    stop_ep = ll10
    out = {"bo": breakout, "bo_nv": breakout_novol, "pb": pullback, "ep": early,
           "stop_bo": stop_bo, "stop_pb": stop_pb, "stop_ep": stop_ep, "close_d": c}
    frames = [f.reindex(dates).stack(future_stack=True).rename(k) for k, f in out.items()]
    df = pd.concat(frames, axis=1).reset_index()
    df.columns = ["date", "ticker"] + list(out)
    df["date"] = df.date.astype("datetime64[ns]")
    arrays = {"c": c.to_numpy(), "h": h.to_numpy(), "l": lo.to_numpy(), "index": c.index, "cols": pd.Index(cols)}
    return df, arrays


def trade_path(x, stop_col, A):
    """R outcome per event: 3R target vs stop vs exit at the close of day DAYS."""
    pos = A["index"].searchsorted(x.date.to_numpy())
    col = A["cols"].get_indexer(x.ticker)
    entry = x.close_d.to_numpy()
    stop = x[stop_col].to_numpy()
    risk = entry - stop
    ok = (risk > 0) & (pos + DAYS < len(A["index"])) & (col >= 0)
    n = len(x)
    r = np.full(n, np.nan)
    reach2 = np.full(n, np.nan)
    stop_next = np.full(n, np.nan)
    idx = np.where(ok)[0]
    p, cl, e, s, rk = pos[idx], col[idx], entry[idx], stop[idx], risk[idx]
    done = np.zeros(len(idx), bool)
    res = np.full(len(idx), np.nan)
    hit2 = np.zeros(len(idx), bool)
    stopped2 = np.zeros(len(idx), bool)
    first_stop = np.zeros(len(idx), bool)
    for k in range(1, DAYS + 1):
        hi, lo = A["h"][p + k, cl], A["l"][p + k, cl]
        hit_stop = lo <= s
        if k == 1:
            first_stop = hit_stop & ~np.isnan(lo)
        # +2R tracking (stop first on a shared day)
        new2 = ~hit2 & ~stopped2 & ~hit_stop & (hi >= e + 2 * rk)
        stopped2 |= ~hit2 & hit_stop
        hit2 |= new2
        live = ~done & ~np.isnan(lo)
        fill = np.where(hi < s, (hi + lo) / 2, s)   # whole day below the stop: gap, fill mid-range
        st = live & hit_stop
        res[st] = (fill[st] - e[st]) / rk[st]
        done |= st
        tg = live & ~hit_stop & (hi >= e + 3 * rk)
        res[tg] = 3.0
        done |= tg
    last = A["c"][p + DAYS, cl]
    rest = ~done
    res[rest] = (last[rest] - e[rest]) / rk[rest]
    r[idx], reach2[idx], stop_next[idx] = res, hit2.astype(float), first_stop.astype(float)
    return r, reach2, stop_next, risk / entry


def ticker_boot(x, reps=400, seed=7):
    a = x.groupby("ticker")[["tu", "e_tu", "td", "e_td"]].sum().to_numpy()
    if len(a) < 20:
        return [np.nan] * 4
    rng = np.random.default_rng(seed)
    b = np.array([a[rng.integers(0, len(a), len(a))].sum(0) for _ in range(reps)])
    return [np.percentile(b[:, 0] / b[:, 1], 2.5), np.percentile(b[:, 0] / b[:, 1], 97.5),
            np.percentile(b[:, 2] / b[:, 3], 2.5), np.percentile(b[:, 2] / b[:, 3], 97.5)]


def main(data_dir, snaps_path, out_dir):
    s = pd.read_parquet(snaps_path, columns=COLS)
    s["date"] = s.date.astype("datetime64[ns]")
    t = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3)].copy()
    del s
    t = t.merge(outcomes(data_dir, t), on=["date", "ticker"]).dropna(subset=["up", "down", "adr_20"])
    sig, A = signal_frames(data_dir, t.ticker.unique(), pd.DatetimeIndex(np.sort(t.date.unique())))
    t = t.merge(sig, on=["date", "ticker"], how="left")
    for c in ["bo", "bo_nv", "pb", "ep"]:
        t[c] = t[c].fillna(False).astype(bool)
    for c in ["spy_above_200", "winner", "loser"]:
        t[c] = t[c].astype(float)
    adr = t.adr_20 / 100
    t["tu"] = (t.up >= 3 * adr).astype(float)
    t["td"] = (t.down <= -3 * adr).astype(float)
    t["adr_q"] = pd.qcut(t.adr_20, 20, labels=False, duplicates="drop")
    t["px_b"] = pd.cut(t.price, [0, 5, 10, 20, 50, np.inf], labels=False)
    cell = t.groupby(["adr_q", "px_b"])
    for k, src in (("tu", "tu"), ("td", "td"), ("w", "winner"), ("l", "loser")):
        t["e_" + k] = cell[src].transform("mean")

    rs80 = t.rs_rating >= 80
    up = t.spy_above_200 == 1
    hi = t.pct_from_52w_high
    bo = t.bo & rs80 & (hi >= -0.15)
    bo_nv = t.bo_nv & rs80 & (hi >= -0.15) & ~t.bo
    pb = t.pb & rs80
    ep = t.ep & rs80 & hi.between(-0.50, -0.25)
    ep_mid = t.ep & t.rs_rating.between(50, 80, inclusive="left") & hi.between(-0.50, -0.25)
    ndates = t.date.nunique()
    rows = []

    def add(group, name, mask, stop_col):
        x = t[mask.fillna(False)]
        if len(x) < 150:
            return
        row = {"key": re.sub(r"[^a-z0-9]+", "_", f"{group} {name}".lower().replace("+", " plus ")).strip("_"),
               "order": len(rows), "group": group, "trait": name, "n": int(len(x)),
               "tickers": int(x.ticker.nunique()), "per_day": float(len(x) / ndates)}
        for period, pm in [("", x.date.notna()), ("_train", x.date <= TRAIN_END), ("_test", x.date > TRAIN_END)]:
            y = x[pm]
            for k, src, nm in (("tu", "tu", "up_adj"), ("td", "td", "down_adj"), ("w", "winner", "win_adj"),
                               ("l", "loser", "lose_adj")):
                row[nm + period] = float(y[src].sum() / y["e_" + k].sum()) if len(y) and y["e_" + k].sum() > 0 else None
        row["up_lo"], row["up_hi"], row["down_lo"], row["down_hi"] = ticker_boot(x)
        if stop_col:
            r, reach2, stop_next, risk = trade_path(x, stop_col, A)
            ok = ~np.isnan(r)
            net = r - TOB / risk
            row.update({"stop_pct_med": float(np.nanmedian(risk[ok])),
                        "stop_adr_med": float(np.nanmedian(risk[ok] / (x.adr_20.to_numpy()[ok] / 100))),
                        "stopped_next": float(np.nanmean(stop_next[ok])), "reach_2r": float(np.nanmean(reach2[ok])),
                        "avg_r": float(np.nanmean(r[ok])), "avg_r_net": float(np.nanmean(net[ok])),
                        "avg_r_net_train": float(np.nanmean(net[ok & (x.date <= TRAIN_END).to_numpy()])),
                        "avg_r_net_test": float(np.nanmean(net[ok & (x.date > TRAIN_END).to_numpy()])),
                        "trades": int(ok.sum())})
        rows.append(row)

    add("Baseline", "All tradable RS 80+ stocks", rs80, None)
    add("Classic breakout", "Breakout on volume (1.4x+)", bo, "stop_bo")
    add("Classic breakout", "Breakout without volume", bo_nv, "stop_bo")
    add("Classic breakout", "Breakout on volume, to a new 52-week high", bo & (hi >= -0.001), "stop_bo")
    add("Classic breakout", "Breakout on volume, SPY above 200-day", bo & up, "stop_bo")
    add("Classic breakout", "Breakout on volume, ADR under 5%", bo & (t.adr_20 < 5), "stop_bo")
    add("Pullback to support", "Pullback to 21 EMA on dry-up", pb, "stop_pb")
    add("Pullback to support", "Pullback, SPY above 200-day", pb & up, "stop_pb")
    add("Pullback to support", "Pullback, ADR under 5%", pb & (t.adr_20 < 5), "stop_pb")
    add("Early pivot", "Early pivot 25-50% off high, RS 80+", ep, "stop_ep")
    add("Early pivot", "Early pivot, RS 50-80", ep_mid, "stop_ep")
    add("Early pivot", "Early pivot RS 80+, SPY above 200-day", ep & up, "stop_ep")
    add("Early pivot", "Early pivot RS 80+, ADR under 5%", ep & (t.adr_20 < 5), "stop_ep")

    meta = [{"label": "breakouts.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "snapshots every 2 sessions (features.py STEP=2) + research-data prices, built 2026-12-03"},
            {"label": "Note", "value": "up_adj/down_adj = 3-ADR runs within 10 sessions vs volatility-matched stocks; avg_r = 3R target / "
                                       "stop / exit at day 20, entry at the signal close; avg_r_net subtracts 0.7% TOB in R."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "breakouts.json"), "w"))
    pd.set_option("display.width", 300)
    cols = ["trait", "n", "per_day", "up_adj", "up_lo", "up_hi", "down_adj", "win_adj", "up_adj_train", "up_adj_test",
            "stop_pct_med", "stop_adr_med", "stopped_next", "reach_2r", "avg_r", "avg_r_net", "avg_r_net_train",
            "avg_r_net_test"]
    print(pd.DataFrame(rows).reindex(columns=cols).round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
