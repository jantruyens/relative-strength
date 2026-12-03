"""Tight stop + sell part into strength + stop to breakeven: does it beat holding?

Usage: python research/big_movers/partials.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR

The user's plan: tight stop, sell part of the position into strength, move the
stop on the rest to breakeven, then let it run. Same entries as stopwidth.py
(candidate pullbacks within 1 ADR of the 21-day EMA, and all candidates; SPY
above its 200-day; entry at the signal close). Stop k x ADR below entry.
At +P R a fraction F is sold; then either the stop on the rest moves to the
entry price (from the next session) or stays at the original stop. The rest exits at the stop or the day-20 close. Compared with
holding the full position to the stop or day 20. Daily bars: a day touching
both the stop and the partial level counts as a stop; a day entirely below
the stop fills mid-range. Costs: 0.7% TOB round trip, in R = 0.7% / stop %.
Writes partials.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakouts import signal_frames  # noqa: E402
from marketfilter import screen  # noqa: E402
from stopwidth import COLS, DAYS, TOB, TRAIN_END  # noqa: E402

CODE = open(os.path.abspath(__file__), encoding="utf-8").read()
STOPS = (0.5, 1.0, 1.5)
PLANS = [(None, 0.0, True), (1.0, 0.5, True), (1.0, 1 / 3, True), (2.0, 0.5, True), (2.0, 1 / 3, True), (3.0, 0.5, True),
         (1.0, 0.5, False), (1.0, 1 / 3, False), (2.0, 0.5, False), (2.0, 1 / 3, False), (3.0, 0.5, False)]
# third item: move the stop on the rest to breakeven (True) or keep the original stop (False)


def simulate(p, c, e, stop_pct, A, part_r, frac, to_be=True):
    s0 = e * (1 - stop_pct)
    risk = e - s0
    stop = s0.copy()
    res = np.zeros(len(e))              # banked R
    left = np.ones(len(e))              # fraction still held
    sold = np.zeros(len(e), bool)
    done = np.zeros(len(e), bool)
    be_stopped = np.zeros(len(e), bool)
    for k in range(1, DAYS + 1):
        hi, lo = A["h"][p + k, c], A["l"][p + k, c]
        live = ~done & ~np.isnan(lo)
        st = live & (lo <= stop)
        fill = np.where(hi < stop, (hi + lo) / 2, stop)
        res[st] += left[st] * (fill[st] - e[st]) / risk[st]
        be_stopped |= st & sold
        done |= st
        if part_r is not None:
            hit = live & ~st & ~sold & (hi >= e + part_r * risk)
            res[hit] += frac * part_r
            left[hit] -= frac
            sold |= hit
            if to_be:
                stop = np.where(hit, e, stop)      # breakeven from the next session
    last = A["c"][p + DAYS, c]
    rest = ~done
    res[rest] += left[rest] * (last[rest] - e[rest]) / risk[rest]
    return res, sold, be_stopped


def main(data_dir, snaps_path, out_dir):
    s = pd.read_parquet(snaps_path, columns=COLS)
    s["date"] = s.date.astype("datetime64[ns]")
    t = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3) & (s.spy_above_200 == 1)].copy().reset_index(drop=True)
    del s
    dates = pd.DatetimeIndex(np.sort(t.date.unique()))
    sig, A = signal_frames(data_dir, t.ticker.unique(), dates)
    t = t.merge(sig[["date", "ticker", "close_d"]], on=["date", "ticker"], how="left")
    ema = pd.DataFrame(A["c"], index=A["index"], columns=A["cols"]).ewm(span=21, adjust=False, min_periods=21).mean()
    e21 = ema.reindex(dates).stack(future_stack=True).rename("ema21").reset_index()
    e21.columns = ["date", "ticker", "ema21"]
    e21["date"] = e21.date.astype("datetime64[ns]")
    t = t.merge(e21, on=["date", "ticker"], how="left")
    adr = t.adr_20 / 100
    d21 = (t.close_d / t.ema21 - 1) / adr
    scr = screen(t)
    sets = {"Candidate pullback (within 1 ADR of 21 EMA)": scr & (d21.abs() <= 1), "Candidate, any zone": scr}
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
            for part_r, frac, to_be in PLANS:
                r, sold, be = simulate(p, c, e, stop_pct, A, part_r, frac, to_be)
                net = r - cost
                label = "Hold all" if part_r is None else (f"Sell {round(frac * 100)}% at +{part_r:g}R, "
                                                          + ("rest to breakeven" if to_be else "keep original stop"))
                rows.append({"key": f"{order}_{k}_{part_r}_{round(frac, 2)}" + ("" if to_be or part_r is None else "_keep"), "set": name, "stop_adr": k, "plan": label,
                             "n": int(len(r)), "partial_hit": float(sold.mean()), "be_stopped": float(be.mean()),
                             "avg_r": float(r.mean()), "avg_r_net": float(net.mean()),
                             "avg_r_net_train": float(net[train].mean()), "avg_r_net_test": float(net[~train].mean()),
                             "sd_r": float(r.std()), "loss_share": float((net < 0).mean())})
    meta = [{"label": "partials.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Note", "value": "avg_r_net = expectancy per trade in R after 0.7% TOB; SPY above 200-day only; entry at the signal close."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "partials.json"), "w"))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).drop(columns="key").round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
