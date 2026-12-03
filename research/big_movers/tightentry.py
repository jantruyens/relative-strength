"""Tight-candle entries: 3 tight days, 3 weeks tight, inside day, with a buy-stop.

Usage: python research/big_movers/tightentry.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR

The user: tight daily or weekly candles (three tight days or weeks the best)
and inside days give entries with tight risk. Unlike the earlier tests (entry
at the close), this one uses the classic trigger: a buy-stop just above the
pattern high, valid for 5 sessions, stop under the pattern low.

Patterns at the signal date (only if the close is still at or below the
pattern high, so the stock hasn't already broken out):
  Inside day      today's high below yesterday's, low above yesterday's.
                  Trigger = today's high, stop = today's low.
  3 tight days    each of the last 3 daily ranges <= 0.6 ADR20 and the
                  3-day high-low range <= 1.2 ADR20.
                  Trigger = 3-day high, stop = 3-day low.
  3 weeks tight   the last 3 completed weekly closes within 1.5% of each other
                  (O'Neil). Trigger = high of those 3 weeks, stop = their low.
  Any day         reference without a pattern: buy above yesterday's high,
                  stop under yesterday's low.
Universes: candidate screen stocks (candidates.py) and strong stocks (RS 80+,
above a rising 50-day). SPY above its 200-day only.
Fill: the first session whose high reaches the trigger; entry at the trigger,
or mid-range if the whole session traded above it (gap). If the entry day's low
also reaches the stop, it counts as a stop (daily bars can't tell the order);
avg_r_net_optimistic instead assumes the low came first, before the entry,
and only checks the stop from the next session. The truth lies between.
Then: stop, or exit at the close 20 sessions after entry. No target.
Costs: 0.7% TOB round trip, in R = 0.7% / stop distance %. Writes tightentry.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakouts import signal_frames  # noqa: E402
from marketfilter import screen  # noqa: E402
from stopwidth import COLS, TOB, TRAIN_END  # noqa: E402

CODE = open(os.path.abspath(__file__), encoding="utf-8").read()
WAIT = 5
HOLD = 20


def pattern_frames(A, dates):
    c = pd.DataFrame(A["c"], index=A["index"], columns=A["cols"])
    h = pd.DataFrame(A["h"], index=A["index"], columns=A["cols"])
    lo = pd.DataFrame(A["l"], index=A["index"], columns=A["cols"])
    adr = (h / lo).rolling(20).mean() - 1
    rng = h / lo - 1
    inside = (h < h.shift(1)) & (lo > lo.shift(1))
    h3, l3 = h.rolling(3).max(), lo.rolling(3).min()
    tight3 = (rng <= 0.6 * adr) & (rng.shift(1) <= 0.6 * adr) & (rng.shift(2) <= 0.6 * adr) & (h3 / l3 - 1 <= 1.2 * adr)
    wc = c.resample("W-FRI").last()
    wh, wl = h.resample("W-FRI").max(), lo.resample("W-FRI").min()
    w3 = (wc.rolling(3).max() / wc.rolling(3).min() - 1 <= 0.015)
    w3_hi, w3_lo = wh.rolling(3).max(), wl.rolling(3).min()
    to_daily = lambda f: f.reindex(c.index, method="ffill")  # noqa: E731  last completed week (Friday = that week)
    out = {
        "inside": inside, "in_trig": h, "in_stop": lo,
        "tight3": tight3, "t3_trig": h3, "t3_stop": l3,
        "wt3": to_daily(w3.astype(float)) == 1, "w3_trig": to_daily(w3_hi), "w3_stop": to_daily(w3_lo),
        "any": c.notna(), "any_trig": h.shift(1), "any_stop": lo.shift(1),
    }
    frames = [f.reindex(dates).stack(future_stack=True).rename(k) for k, f in out.items()]
    df = pd.concat(frames, axis=1).reset_index()
    df.columns = ["date", "ticker"] + list(out)
    df["date"] = df.date.astype("datetime64[ns]")
    return df


def trade(p, cl, trig, stop, A, entry_day_stop=True):
    n = len(p)
    entry = np.full(n, np.nan)
    epos = np.full(n, -1)
    for k in range(1, WAIT + 1):
        hi, lo = A["h"][p + k, cl], A["l"][p + k, cl]
        new = (epos < 0) & (hi >= trig)
        entry[new] = np.where(lo[new] > trig[new], (hi[new] + lo[new]) / 2, trig[new])
        epos[new] = p[new] + k
    ok = (epos >= 0) & (entry > stop)
    r = np.full(n, np.nan)
    first_day_stop = np.zeros(n, bool)
    idx = np.where(ok)[0]
    e, s, q, c = entry[idx], stop[idx], epos[idx], cl[idx]
    risk = e - s
    res = np.full(len(idx), np.nan)
    done = np.zeros(len(idx), bool)
    for k in range(0 if entry_day_stop else 1, HOLD + 1):
        hi, lo = A["h"][q + k, c], A["l"][q + k, c]
        live = ~done & ~np.isnan(lo)
        st = live & (lo <= s)
        if k == 0:
            first_day_stop[idx] = st
        fill = np.where(hi < s, (hi + lo) / 2, s)
        res[st] = (fill[st] - e[st]) / risk[st]
        done |= st
    last = A["c"][q + HOLD, c]
    res[~done] = (last[~done] - e[~done]) / risk[~done]
    r[idx] = res
    return r, ok, entry, first_day_stop


def main(data_dir, snaps_path, out_dir):
    s = pd.read_parquet(snaps_path, columns=COLS)
    s["date"] = s.date.astype("datetime64[ns]")
    t = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3) & (s.spy_above_200 == 1)].copy().reset_index(drop=True)
    del s
    dates = pd.DatetimeIndex(np.sort(t.date.unique()))
    sig, A = signal_frames(data_dir, t.ticker.unique(), dates)
    t = t.merge(sig[["date", "ticker", "close_d"]], on=["date", "ticker"], how="left")
    t = t.merge(pattern_frames(A, dates), on=["date", "ticker"], how="left")
    scr = screen(t)
    strong = (t.rs_rating >= 80) & (t.above_50 == 1) & (t.sma50_rising == 1)
    pos_all = A["index"].searchsorted(t.date.to_numpy())
    col_all = A["cols"].get_indexer(t.ticker)
    room = (pos_all + WAIT + HOLD < len(A["index"])) & (col_all >= 0)
    patterns = {"Inside day": ("inside", "in_trig", "in_stop"), "3 tight days": ("tight3", "t3_trig", "t3_stop"),
                "3 weeks tight": ("wt3", "w3_trig", "w3_stop"),
                "Any day (buy above yesterday's high)": ("any", "any_trig", "any_stop")}
    rows = []
    for uo, (uname, umask) in enumerate((("Candidate screen", scr), ("Strong stocks (RS 80+, rising 50-day)", strong))):
        for po, (pname, (flag, tcol, scol)) in enumerate(patterns.items()):
            m = (umask.fillna(False) & t[flag].fillna(False).astype(bool) & room & t[tcol].notna() & t[scol].notna()
                 & (t.close_d <= t[tcol])).to_numpy()
            x = t[m]
            if len(x) < 100:
                continue
            r, ok, entry, fds = trade(pos_all[m], col_all[m], (x[tcol] * 1.001).to_numpy(), x[scol].to_numpy(), A)
            r_opt, _, _, _ = trade(pos_all[m], col_all[m], (x[tcol] * 1.001).to_numpy(), x[scol].to_numpy(), A, False)
            risk = (entry - x[scol].to_numpy()) / entry
            adr = (x.adr_20 / 100).to_numpy()
            net = r - TOB / risk
            train = (x.date <= TRAIN_END).to_numpy()
            ok_tr, ok_te = ok & train, ok & ~train
            rows.append({
                "key": f"{uo}_{po}", "universe": uname, "pattern": pname, "signals": int(len(x)),
                "per_day": float(len(x) / t.date.nunique()), "triggered": float(ok.mean()), "trades": int(ok.sum()),
                "stop_pct_med": float(np.nanmedian(risk[ok])), "stop_adr_med": float(np.nanmedian(risk[ok] / adr[ok])),
                "stopped_entry_day": float(fds[ok].mean()), "avg_r": float(np.nanmean(r[ok])),
                "cost_r_med": float(np.nanmedian(TOB / risk[ok])), "avg_r_net": float(np.nanmean(net[ok])),
                "avg_r_net_optimistic": float(np.nanmean((r_opt - TOB / risk)[ok])),
                "avg_r_net_train": float(np.nanmean(net[ok_tr])), "avg_r_net_test": float(np.nanmean(net[ok_te])),
                "win_share": float((net[ok] > 0).mean()), "avg_pct_net": float(np.nanmean(net[ok] * risk[ok])),
                "big_win_share": float((r[ok] >= 3).mean()),
            })
    meta = [{"label": "tightentry.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Note", "value": "Buy-stop 0.1% above the pattern high, valid 5 sessions; stop under the pattern low; exit at stop or the "
                                       "close 20 sessions after entry; avg_r_net after 0.7% TOB; SPY above 200-day only."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "tightentry.json"), "w"))
    pd.set_option("display.width", 260)
    print(pd.DataFrame(rows).drop(columns="key").round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
