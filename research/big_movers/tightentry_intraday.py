"""Tight-candle buy-stop entries, with the entry day resolved on 1-hour bars.

Usage: python research/big_movers/tightentry_intraday.py DATA_DIR SNAPSHOTS_PARQUET BARS_1H_PARQUET OUT_DIR

Same patterns, universe and exits as tightentry.py (candidate screen, SPY
above its 200-day, buy-stop 0.1% above the pattern high valid 5 sessions,
stop under the pattern low, exit at the stop or the close 20 sessions after
entry). Daily bars can't tell whether the entry day's low came before or after
the trigger; 1-hour bars (Yahoo, last ~730 days) can:
  - waiting days: if the pattern low breaks before the trigger, the setup has
    failed and the order is cancelled (what a trader would do); the
    'keep order' variant leaves it working
  - trigger hour: entry at the trigger, or at the hour's open if it opened
    above it (gap); if that same hour also reaches the stop, it counts as a stop
  - rest of the entry day: stop if a later hour reaches it
  - later days: daily bars as before (a day entirely below the stop fills
    mid-range)
Hourly prices are scaled to the daily (split-adjusted) series per day using
the day's last close. Only entries inside the hourly window. The daily-only
pessimistic/optimistic results for the same trades are shown for comparison.
Costs: 0.7% TOB round trip, in R. Writes tightentry_intraday.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakouts import signal_frames  # noqa: E402
from marketfilter import screen  # noqa: E402
from stopwidth import COLS, TOB  # noqa: E402
from tightentry import HOLD, WAIT, pattern_frames, trade  # noqa: E402

CODE = open(os.path.abspath(__file__), encoding="utf-8").read()


def hourly_index(path):
    b = pd.read_parquet(path)
    b["ts"] = pd.to_datetime(b.ts, utc=True).dt.tz_convert("America/New_York")
    b = b[(b.ts.dt.hour >= 9) & (b.ts.dt.hour < 16)].sort_values(["ticker", "ts"])
    b["day"] = b.ts.dt.tz_localize(None).dt.normalize()
    return {k: g[["open", "high", "low", "close"]].to_numpy() for k, g in b.groupby(["ticker", "day"])}, b.day.min()


def resolve(x, trig, stop, A, H, keep_order=False):
    """R per signal with the entry day on hourly bars; NaN = no trade (not triggered, cancelled or no data)."""
    pos = A["index"].searchsorted(x.date.to_numpy())
    col = A["cols"].get_indexer(x.ticker)
    tick = x.ticker.to_numpy()
    out = np.full(len(x), np.nan)
    status = np.empty(len(x), dtype=object)
    for i in range(len(x)):
        p, c, tg, st = pos[i], col[i], trig[i], stop[i]
        entry = None
        for k in range(1, WAIT + 1):
            q = p + k
            hi, lo = A["h"][q, c], A["l"][q, c]
            if np.isnan(hi):
                continue
            if hi < tg:                                   # no trigger this day
                if lo <= st and not keep_order:
                    status[i] = "cancelled"
                    break
                continue
            day = A["index"][q]
            bars = H.get((tick[i], day))
            if bars is None or not np.isfinite(bars[-1, 3]) or bars[-1, 3] <= 0:
                status[i] = "no hourly data"
                break
            f = A["c"][q, c] / bars[-1, 3]
            o, h, l = bars[:, 0] * f, bars[:, 1] * f, bars[:, 2] * f
            j0 = None
            for j in range(len(h)):
                if h[j] >= tg:
                    j0 = j
                    break
                if l[j] <= st and not keep_order:
                    break
            if j0 is None:                                # stop broke first (cancel) or scaling miss
                status[i] = "cancelled" if not keep_order else "no fill"
                break
            entry = max(tg, o[j0])
            if entry <= st:
                status[i] = "no fill"
                break
            risk = entry - st
            if l[j0] <= st or (l[j0 + 1:] <= st).any():
                out[i] = (st - entry) / risk
                status[i] = "stopped entry day"
                break
            r = None
            for d in range(1, HOLD + 1):
                hi2, lo2 = A["h"][q + d, c], A["l"][q + d, c]
                if np.isnan(lo2):
                    continue
                if lo2 <= st:
                    fill = (hi2 + lo2) / 2 if hi2 < st else st
                    r = (fill - entry) / risk
                    break
            if r is None:
                r = (A["c"][q + HOLD, c] - entry) / risk
            out[i] = r - TOB / (risk / entry)
            if status[i] is None:
                status[i] = "traded"
            break
        if status[i] is None:
            status[i] = "not triggered"
        if status[i] == "stopped entry day":
            out[i] -= TOB / (risk / entry)
    return out, status


def main(data_dir, snaps_path, bars_path, out_dir):
    H, first_day = hourly_index(bars_path)
    s = pd.read_parquet(snaps_path, columns=COLS)
    s["date"] = s.date.astype("datetime64[ns]")
    t = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3) & (s.spy_above_200 == 1) & (s.date >= first_day)].copy()
    t = t[screen(t)].reset_index(drop=True)
    del s
    dates = pd.DatetimeIndex(np.sort(t.date.unique()))
    sig, A = signal_frames(data_dir, t.ticker.unique(), dates)
    t = t.merge(sig[["date", "ticker", "close_d"]], on=["date", "ticker"], how="left")
    t = t.merge(pattern_frames(A, dates), on=["date", "ticker"], how="left")
    pos_all = A["index"].searchsorted(t.date.to_numpy())
    col_all = A["cols"].get_indexer(t.ticker)
    room = (pos_all + WAIT + HOLD < len(A["index"])) & (col_all >= 0)
    patterns = {"Inside day": ("inside", "in_trig", "in_stop"), "3 tight days": ("tight3", "t3_trig", "t3_stop"),
                "3 weeks tight": ("wt3", "w3_trig", "w3_stop"),
                "Any day (buy above yesterday's high)": ("any", "any_trig", "any_stop")}
    rows = []
    for po, (pname, (flag, tcol, scol)) in enumerate(patterns.items()):
        m = (t[flag].fillna(False).astype(bool) & room & t[tcol].notna() & t[scol].notna() & (t.close_d <= t[tcol])).to_numpy()
        x = t[m]
        trig, stop = (x[tcol] * 1.001).to_numpy(), x[scol].to_numpy()
        r_h, st_h = resolve(x, trig, stop, A, H)
        r_k, _ = resolve(x, trig, stop, A, H, keep_order=True)
        r_d, ok_d, entry_d, _ = trade(pos_all[m], col_all[m], trig, stop, A)
        r_o, _, _, _ = trade(pos_all[m], col_all[m], trig, stop, A, False)
        risk_d = (entry_d - stop) / entry_d
        has = st_h != "no hourly data"
        tr = ~np.isnan(r_h)
        counts = pd.Series(st_h).value_counts().to_dict()
        rows.append({
            "key": f"{po}", "pattern": pname, "signals": int(len(x)), "with_hourly": int(has.sum()),
            "trades_hourly": int(tr.sum()), "cancelled": int(counts.get("cancelled", 0)),
            "stopped_entry_day": float((st_h[tr] == "stopped entry day").mean()) if tr.any() else None,
            "avg_r_net_hourly": float(np.nanmean(r_h)) if tr.any() else None,
            "avg_r_net_keep_order": float(np.nanmean(r_k)) if (~np.isnan(r_k)).any() else None,
            "win_share_hourly": float((r_h[tr] > 0).mean()) if tr.any() else None,
            "avg_r_net_daily_pessimistic": float(np.nanmean((r_d - TOB / risk_d)[ok_d & has])),
            "avg_r_net_daily_optimistic": float(np.nanmean((r_o - TOB / risk_d)[ok_d & has])),
            "stop_pct_med": float(np.nanmedian(risk_d[ok_d & has])),
        })
    meta = [{"label": "tightentry_intraday.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Window", "value": f"Hourly bars from {first_day.date()}; candidate screen, SPY above 200-day; mostly the 2025-26 regime."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "tightentry_intraday.json"), "w"))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).drop(columns="key").round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
