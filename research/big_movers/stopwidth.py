"""Stop width vs expectancy: is a tight stop on a pullback worth it?

Usage: python research/big_movers/stopwidth.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR
(SNAPSHOTS from features.py with STEP=2.)

The user prefers pullbacks because a tight stop allows a bigger position.
With a fixed euro risk per trade, what matters is expectancy in R:
win rate x win in R - loss rate x 1R - costs in R. This tests stop widths of
0.5, 0.75, 1, 1.5 and 2 ADR below the entry (the stock's own ADR20), with
targets of 2R and 3R, or no target (exit at the close of day 20), for:
  Candidate pullback   candidate screen stock (candidates.py rules) within
                       1 ADR of its 21-day EMA (either side)
  Candidate, any zone  every candidate screen stock
  RS 80+ pullback      breakouts.py pullback definition (21 EMA, dry-up)
  RS 80+ breakout      breakouts.py breakout on 1.4x+ volume
Only days with SPY above its 200-day (the user's rule). Entry at the signal
close (daily bars; an intraday entry near support can do better). A day that
touches stop and target counts as a stop; a day entirely below the stop fills
mid-range. Costs: 0.7% Belgian TOB round trip, in R = 0.7% / stop %.
Train 2021-24 / test 2025-26. Writes stopwidth.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakouts import signal_frames  # noqa: E402
from marketfilter import screen  # noqa: E402

CODE = open(os.path.abspath(__file__), encoding="utf-8").read()
TRAIN_END = "2024-12-31"
TOB = 0.007
DAYS = 20
STOPS = (0.5, 0.75, 1.0, 1.5, 2.0)
TARGETS = (2.0, 3.0, None)
COLS = ["date", "ticker", "price", "dollar_vol_50_m", "adr_20", "rs_rating", "pct_from_52w_high", "above_50",
        "sma50_rising", "dots_20", "ep9m_20", "si_pct_shares_approx", "spy_above_200"]


def simulate(p, c, e, stop_pct, A, target_r):
    """R per trade for entries at index rows p, columns c, entry e, stop distance stop_pct."""
    s = e * (1 - stop_pct)
    risk = e - s
    tg = e + target_r * risk if target_r else np.full(len(e), np.inf)
    res = np.full(len(e), np.nan)
    done = np.zeros(len(e), bool)
    outcome = np.zeros(len(e), np.int8)       # 1 target, -1 stop, 0 time exit
    next_stop = np.zeros(len(e), bool)
    for k in range(1, DAYS + 1):
        hi, lo = A["h"][p + k, c], A["l"][p + k, c]
        live = ~done & ~np.isnan(lo)
        st = live & (lo <= s)
        if k == 1:
            next_stop = st.copy()
        fill = np.where(hi < s, (hi + lo) / 2, s)
        res[st] = (fill[st] - e[st]) / risk[st]
        outcome[st] = -1
        done |= st
        hit = live & ~st & (hi >= tg)
        res[hit] = target_r if target_r else 0
        outcome[hit] = 1
        done |= hit
    last = A["c"][p + DAYS, c]
    rest = ~done
    res[rest] = (last[rest] - e[rest]) / risk[rest]
    return res, outcome, next_stop


def main(data_dir, snaps_path, out_dir):
    s = pd.read_parquet(snaps_path, columns=COLS)
    s["date"] = s.date.astype("datetime64[ns]")
    t = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3) & (s.spy_above_200 == 1)].copy().reset_index(drop=True)
    del s
    dates = pd.DatetimeIndex(np.sort(t.date.unique()))
    sig, A = signal_frames(data_dir, t.ticker.unique(), dates)
    t = t.merge(sig[["date", "ticker", "bo", "pb", "close_d"]], on=["date", "ticker"], how="left")
    ema = pd.DataFrame(A["c"], index=A["index"], columns=A["cols"]).ewm(span=21, adjust=False, min_periods=21).mean()
    e21 = ema.reindex(dates).stack(future_stack=True).rename("ema21").reset_index()
    e21.columns = ["date", "ticker", "ema21"]
    e21["date"] = e21.date.astype("datetime64[ns]")
    t = t.merge(e21, on=["date", "ticker"], how="left")
    for col in ("bo", "pb"):
        t[col] = t[col].fillna(False).astype(bool)
    adr = t.adr_20 / 100
    d21 = (t.close_d / t.ema21 - 1) / adr
    scr = screen(t)
    rs80 = t.rs_rating >= 80
    sets = {
        "Candidate pullback (within 1 ADR of 21 EMA)": scr & (d21.abs() <= 1),
        "Candidate, any zone": scr,
        "RS 80+ pullback to 21 EMA on dry-up": t.pb & rs80,
        "RS 80+ breakout on volume": t.bo & rs80 & (t.pct_from_52w_high >= -0.15),
    }
    pos_all = A["index"].searchsorted(t.date.to_numpy())
    col_all = A["cols"].get_indexer(t.ticker)
    rows = []
    for order, (name, mask) in enumerate(sets.items()):
        m = (mask.fillna(False) & (pos_all + DAYS < len(A["index"])) & (col_all >= 0)
             & t.close_d.notna() & t.adr_20.notna()).to_numpy()
        x = t[m]
        p, c, e, a = pos_all[m], col_all[m], x.close_d.to_numpy(), (x.adr_20 / 100).to_numpy()
        train = (x.date <= TRAIN_END).to_numpy()
        for k in STOPS:
            stop_pct = k * a
            cost = TOB / stop_pct
            for tr in TARGETS:
                r, out, nxt = simulate(p, c, e, stop_pct, A, tr)
                net = r - cost
                rows.append({
                    "key": f"{order}_{k}_{tr or 'none'}", "set": name, "order": order, "stop_adr": k,
                    "target_r": tr, "n": int(len(r)), "stop_pct_med": float(np.median(stop_pct)),
                    "win": float((out == 1).mean()), "stopped": float((out == -1).mean()),
                    "stopped_next": float(nxt.mean()), "avg_r": float(np.mean(r)), "cost_r": float(np.mean(cost)),
                    "avg_r_net": float(np.mean(net)), "avg_r_net_train": float(np.mean(net[train])),
                    "avg_r_net_test": float(np.mean(net[~train])),
                    "avg_pct_net": float(np.mean(net * stop_pct)),   # per trade, as % of position value
                })
    meta = [{"label": "stopwidth.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "snapshots every 2 sessions (features.py STEP=2) + research-data prices, built 2026-12-03"},
            {"label": "Note", "value": "avg_r_net = expectancy per trade in R after 0.7% TOB; SPY above 200-day only; entry at the signal close."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "stopwidth.json"), "w"))
    pd.set_option("display.width", 250)
    r = pd.DataFrame(rows)
    print(r[["set", "stop_adr", "target_r", "n", "stop_pct_med", "win", "stopped", "stopped_next", "avg_r", "cost_r",
             "avg_r_net", "avg_r_net_train", "avg_r_net_test", "avg_pct_net"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
