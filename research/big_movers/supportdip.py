"""Intraday pullbacks to support on 1-hour bars: buy the reclaim, stop under the dip.

Usage: python research/big_movers/supportdip.py DATA_DIR SNAPSHOTS_PARQUET BARS_1H_PARQUET OUT_DIR

The user's entry: a candidate stock pulls back intraday to support (or just
below it) and holds; buy, stop under the dip. Support types, all built from
data up to the previous close:
  ma       10-day SMA, 21-day EMA, 50-day SMA
  weekly   weekly highs or lows touched in at least two different weeks
           (within 0.5 ADR of each other) over the last 52 completed weeks
  flip     old resistance: a daily swing high (highest of 5 sessions either
           side) in the last 120 sessions that price has since closed above
  breakout breakout and gap levels from the last 30 sessions: the prior
           50-day high a close broke through, or the top of the day before an
           unfilled gap up
For each type, the nearest level below the previous close counts. Universe:
candidate screen stocks (candidates.py) with SPY above its 200-day, on the
two sessions after each snapshot. Hourly bars from January 2024.

Entry (per type) on the hourly bars of the day:
  - the dip: an hourly low reaches the level (within 0.1 ADR above it) without
    breaking more than 0.5 ADR below it (deeper = level failed, no trade)
  - the reclaim: the first hourly close at or above the level, at or after the
    dip bar; buy at that close
  - stop, three variants: 0.1% under the day's low up to the entry bar (the
    dip), 0.5 ADR under the level (or the dip, if lower), 1 ADR under the entry
Baselines: 'Limit at the level' (buy at the level when touched, stop 0.5 ADR
under it) and 'Any dip' (same reclaim logic around the previous close
instead of a support level: the day trades at least 0.5 ADR below the
previous close, then an hourly close back above the day's open).
Exit: stop (rest of the entry day on hourly bars, later days on daily bars,
a day entirely below the stop fills mid-range) or the close 20 sessions later.
Costs: 0.7% TOB round trip, in R. Writes supportdip.json.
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
from tightentry_intraday import hourly_index  # noqa: E402

CODE = open(os.path.abspath(__file__), encoding="utf-8").read()
HOLD = 20
TYPES = ("ma", "weekly", "flip", "breakout")


def daily_levels(A):
    """Per ticker arrays used to find support levels."""
    c = pd.DataFrame(A["c"], index=A["index"], columns=A["cols"])
    h = pd.DataFrame(A["h"], index=A["index"], columns=A["cols"])
    lo = pd.DataFrame(A["l"], index=A["index"], columns=A["cols"])
    out = {
        "sma10": c.rolling(10).mean().to_numpy(), "ema21": c.ewm(span=21, adjust=False, min_periods=21).mean().to_numpy(),
        "sma50": c.rolling(50).mean().to_numpy(),
        "adr": ((h / lo).rolling(20).mean() - 1).to_numpy(),
        "swing_hi": (h == h.rolling(11, center=True).max()).to_numpy(),          # 5 sessions either side
        "hh50": h.shift(1).rolling(50).max().to_numpy(),
    }
    wk = c.index.to_period("W-FRI")
    out["week"] = np.asarray(wk.astype(str))
    return out


def weekly_supports(A, col, p, adr_px, wk):
    """Levels from weekly highs/lows touched in 2+ different weeks, last 52 completed weeks before day p."""
    cur = wk[p]
    start = max(0, p - 270)
    weeks = wk[start:p]
    mask = weeks != cur
    if mask.sum() < 20:
        return []
    hi, lo = A["h"][start:p, col][mask], A["l"][start:p, col][mask]
    w = weeks[mask]
    df = pd.DataFrame({"w": w, "h": hi, "l": lo}).dropna().groupby("w").agg(h=("h", "max"), l=("l", "min")).tail(52)
    if len(df) < 10:
        return []
    pts = np.concatenate([df.h.to_numpy(), df.l.to_numpy()])
    wid = np.concatenate([np.arange(len(df)), np.arange(len(df))])
    levels = []
    for i, v in enumerate(pts):
        near = np.abs(pts - v) <= 0.5 * adr_px
        if len(set(wid[near])) >= 2:
            levels.append(float(np.median(pts[near])))
    return sorted(set(np.round(levels, 4)))


def supports(A, L, col, p):
    """Nearest support level below the previous close (day p-1) for each type, using data up to p-1."""
    q = p - 1
    prev = A["c"][q, col]
    adr = L["adr"][q, col]
    if not np.isfinite(prev) or not np.isfinite(adr) or adr <= 0:
        return {}
    adr_px = adr * prev
    below = lambda xs: max([x for x in xs if np.isfinite(x) and x < prev], default=np.nan)  # noqa: E731
    res = {"ma": below([L["sma10"][q, col], L["ema21"][q, col], L["sma50"][q, col]])}
    res["weekly"] = below(weekly_supports(A, col, p, adr_px, L["week"]))
    lo_i = max(0, q - 120)
    sw = np.where(L["swing_hi"][lo_i:q - 4, col])[0] + lo_i                    # confirmed swing highs
    flips = [A["h"][i, col] for i in sw if np.nanmax(A["c"][i + 1:q + 1, col]) > A["h"][i, col]]
    res["flip"] = below(flips)
    bo = []
    for i in range(max(1, q - 30), q + 1):
        hh = L["hh50"][i, col]
        if np.isfinite(hh) and A["c"][i, col] > hh and A["c"][i - 1, col] <= hh:
            bo.append(hh)
        if A["l"][i, col] > A["h"][i - 1, col] and np.nanmin(A["l"][i:q + 1, col]) > A["h"][i - 1, col]:
            bo.append(A["h"][i - 1, col])
    res["breakout"] = below(bo)
    return res


def after_entry(A, col, p, entry, stop, rest_lows):
    """R of a trade entered on day p (hourly rest_lows = lows of later bars that day)."""
    risk = entry - stop
    if (rest_lows <= stop).any():
        return (stop - entry) / risk
    for d in range(1, HOLD + 1):
        hi, lo = A["h"][p + d, col], A["l"][p + d, col]
        if np.isnan(lo):
            continue
        if lo <= stop:
            return (((hi + lo) / 2 if hi < stop else stop) - entry) / risk
    return (A["c"][p + HOLD, col] - entry) / risk


def main(data_dir, snaps_path, bars_path, out_dir):
    H, first_day = hourly_index(bars_path)
    s = pd.read_parquet(snaps_path, columns=COLS)
    s["date"] = s.date.astype("datetime64[ns]")
    t = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3) & (s.spy_above_200 == 1) & (s.date >= first_day)].copy()
    t = t[screen(t)].reset_index(drop=True)
    del s
    dates = pd.DatetimeIndex(np.sort(t.date.unique()))
    _, A = signal_frames(data_dir, t.ticker.unique(), dates)
    L = daily_levels(A)
    pos0 = A["index"].searchsorted(t.date.to_numpy())
    col0 = A["cols"].get_indexer(t.ticker)
    recs = []
    for i in range(len(t)):
        c = col0[i]
        if c < 0:
            continue
        for k in (1, 2):                                # the two sessions after the snapshot
            p = pos0[i] + k
            if p + HOLD >= len(A["index"]):
                continue
            day = A["index"][p]
            bars = H.get((t.ticker.iat[i], day))
            if bars is None or len(bars) < 3 or not np.isfinite(bars[-1, 3]) or bars[-1, 3] <= 0:
                continue
            f = A["c"][p, c] / bars[-1, 3]
            o, h, lo, cl = (bars[:, j] * f for j in range(4))
            prev = A["c"][p - 1, c]
            adr_px = L["adr"][p - 1, c] * prev
            if not np.isfinite(adr_px) or adr_px <= 0:
                continue
            levels = supports(A, L, c, p)
            base = {"ticker": t.ticker.iat[i], "date": day, "year": day.year}
            for typ in TYPES + ("limit",):
                lvl = levels.get(typ if typ != "limit" else "ma", np.nan)
                if typ == "limit":                      # limit order at the nearest MA, stop 0.5 ADR under
                    if not np.isfinite(lvl):
                        continue
                    j = np.where(lo <= lvl)[0]
                    if not len(j) or o[j[0]] < lvl - 0.5 * adr_px:
                        continue
                    entry = min(lvl, o[j[0]])
                    stop = lvl - 0.5 * adr_px
                    if entry <= stop:
                        continue
                    hit_same = lo[j[0]] <= stop
                    r = (stop - entry) / (entry - stop) if hit_same else after_entry(A, c, p, entry, stop, lo[j[0] + 1:])
                    recs.append({**base, "type": "Limit buy at the nearest MA", "stop": "level", "r": r, "risk": (entry - stop) / entry,
                                 "adr": adr_px / prev})
                    continue
                if not np.isfinite(lvl):
                    continue
                touch = np.where((lo <= lvl + 0.1 * adr_px))[0]
                if not len(touch):
                    continue
                j0 = touch[0]
                if (lo[: j0 + 1] < lvl - 0.5 * adr_px).any():
                    continue
                rec = [j for j in range(j0, len(cl)) if cl[j] >= lvl and lo[: j + 1].min() >= lvl - 0.5 * adr_px]
                if not rec:
                    continue
                j = rec[0]
                entry, dip = cl[j], lo[: j + 1].min()
                stops = {"dip": dip * 0.999, "level": min(dip * 0.999, lvl - 0.5 * adr_px), "adr1": entry - adr_px}
                for sname, stop in stops.items():
                    if entry <= stop:
                        continue
                    r = after_entry(A, c, p, entry, stop, lo[j + 1:])
                    recs.append({**base, "type": typ, "stop": sname, "r": r, "risk": (entry - stop) / entry,
                                 "adr": adr_px / prev})
            # baseline: any dip of 0.5+ ADR below the previous close, reclaim of the day's open
            dipj = np.where(lo <= prev - 0.5 * adr_px)[0]
            if len(dipj):
                rec = [j for j in range(dipj[0], len(cl)) if cl[j] >= o[0]]
                if rec:
                    j = rec[0]
                    entry, dip = cl[j], lo[: j + 1].min()
                    for sname, stop in {"dip": dip * 0.999, "level": dip * 0.999 - 0.5 * adr_px, "adr1": entry - adr_px}.items():
                        if entry > stop:
                            recs.append({**base, "type": "Any dip (0.5+ ADR), reclaim of the open", "stop": sname, "r":
                                         after_entry(A, c, p, entry, stop, lo[j + 1:]), "risk": (entry - stop) / entry,
                                         "adr": adr_px / prev})
    d = pd.DataFrame(recs)
    d["net"] = d.r - TOB / d.risk
    names = {"ma": "Moving average (10/21 EMA/50)", "weekly": "Weekly level touched 2+ times",
             "flip": "Old resistance turned support", "breakout": "Breakout or gap level"}
    d["type"] = d.type.replace(names)
    rows = []
    stop_names = {"dip": "0.1% under the dip low", "level": "0.5 ADR under the level (or the dip, if lower)",
                  "adr1": "1 ADR under the entry"}
    for order, ((typ, sname), x) in enumerate(d.groupby(["type", "stop"], sort=False)):
        g = x.groupby("ticker").net.agg(["sum", "size"]).to_numpy()
        rng = np.random.default_rng(3)
        b = [(lambda q: q[:, 0].sum() / q[:, 1].sum())(g[rng.integers(0, len(g), len(g))]) for _ in range(1000)]
        rows.append({"key": f"t{order}", "type": typ, "stop": stop_names[sname], "trades": int(len(x)), "per_week": float(len(x) / (d.date.nunique() / 5)),
                     "stop_pct_med": float(x.risk.median()), "stop_adr_med": float((x.risk / x.adr).median()),
                     "avg_r": float(x.r.mean()), "avg_r_net": float(x.net.mean()),
                     "net_lo": float(np.percentile(b, 2.5)), "net_hi": float(np.percentile(b, 97.5)),
                     "net_2024": float(x[x.year == 2024].net.mean()), "net_2025_26": float(x[x.year >= 2025].net.mean()),
                     "win_share": float((x.net > 0).mean()), "big_win_share": float((x.r >= 3).mean()),
                     "stopped_share": float((x.r <= -0.99).mean())})
    meta = [{"label": "supportdip.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Window", "value": f"Hourly bars from {first_day.date()}; candidate screen, SPY above 200-day; mostly the 2025-26 regime."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "supportdip.json"), "w"))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).drop(columns="key").round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
