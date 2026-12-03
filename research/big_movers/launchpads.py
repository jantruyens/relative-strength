"""Launchpads (Ross Haber): moving averages converging in a tight bunch beneath price.

Usage: python research/big_movers/launchpads.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR
(SNAPSHOTS from features.py with STEP=2.)

Definition (daily, split-adjusted closes, no future data):
  bunch   = 10-, 21- and 50-day SMA
  tight   = (max - min of the bunch) / close <= 1 ADR20, and at most half the
            spread it had 40 sessions earlier (tighter than before)
  beneath = close no more than 0.5 ADR below the top of the bunch (a slight
            undercut is allowed) and above the 150-day (30-week) SMA
  turning = 10- and 21-day rising over 5 sessions, 50-day and 150-day flat or
            rising (50-day >= 0.2% below its level 10 sessions ago, 150-day
            >= 0.5% below its level 20 sessions ago)
No near-the-high requirement: results are split by distance from the 52-week
high, so Stage 1->2 launchpads 30-50% off the high are covered.
Group launch: in an industry with 5+ tradable members, 3 or more launchpads
among the industry's 10 highest RS stocks that day.
Stop room: distance from the close down to the 21-day SMA, in %.
Outcomes vs volatility-matched stocks (20 ADR quantiles x 5 price bands):
3-ADR runs up / down within 10 sessions, +50% / -30% closes within 40
sessions. Train 2021-24 / test 2025-26. 95% intervals: bootstrap over tickers.
Writes launchpads.json.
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
MAX_SPREAD = float(os.environ.get("LP_SPREAD", "1"))  # bunch width limit in ADR
COLS = ["date", "ticker", "close_adj", "price", "dollar_vol_50_m", "adr_20", "rs_rating", "pct_from_52w_high",
        "above_50", "sma50_rising", "dots_20", "vol_ratio_5_50", "spy_above_200", "industry", "winner", "loser"]


def ma_frames(data_dir, tickers, dates):
    close = pd.read_parquet(f"{data_dir}/close.parquet")
    close = close[close.SPY.notna()]
    c = close[[t for t in tickers if t in close.columns]].astype("float64")
    s10, s21, s50, s150 = (c.rolling(n, min_periods=n).mean() for n in (10, 21, 50, 150))
    top = np.maximum(np.maximum(s10, s21), s50)
    bot = np.minimum(np.minimum(s10, s21), s50)
    spread = (top - bot) / c
    out = {
        "spread": spread, "spread_prev": spread.shift(40), "top": top, "s21": s21, "s150": s150,
        "rise10": s10 > s10.shift(5), "rise21": s21 > s21.shift(5),
        "flat50": s50 >= s50.shift(10) * 0.998, "flat150": s150 >= s150.shift(20) * 0.995,
    }
    frames = [f.reindex(dates).stack().rename(k) for k, f in out.items()]
    df = pd.concat(frames, axis=1).reset_index()
    df.columns = ["date", "ticker"] + list(out)
    df["date"] = df.date.astype("datetime64[ns]")
    return df


def ticker_boot(x, reps=400, seed=5):
    a = x.groupby("ticker")[["tu", "e_tu", "td", "e_td", "w", "e_w"]].sum().to_numpy()
    if len(a) < 20:
        return [np.nan] * 6
    rng = np.random.default_rng(seed)
    b = np.array([a[rng.integers(0, len(a), len(a))].sum(0) for _ in range(reps)])
    res = []
    for i in (0, 2, 4):
        r = b[:, i] / b[:, i + 1]
        res += [np.percentile(r, 2.5), np.percentile(r, 97.5)]
    return res


def main(data_dir, snaps_path, out_dir):
    s = pd.read_parquet(snaps_path, columns=COLS)
    s["date"] = s.date.astype("datetime64[ns]")
    t = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3)].copy()
    del s
    t = t.merge(outcomes(data_dir, t), on=["date", "ticker"]).dropna(subset=["up", "down", "adr_20"])
    t = t.merge(ma_frames(data_dir, t.ticker.unique(), pd.DatetimeIndex(np.sort(t.date.unique()))),
                on=["date", "ticker"], how="left")
    for c in ["above_50", "sma50_rising", "spy_above_200", "winner", "loser"]:
        t[c] = t[c].astype(float)
    adr = t.adr_20 / 100
    t["tu"] = (t.up >= 3 * adr).astype(float)
    t["td"] = (t.down <= -3 * adr).astype(float)
    t["w"] = t.winner
    t["l"] = t.loser
    t["adr_q"] = pd.qcut(t.adr_20, 20, labels=False, duplicates="drop")
    t["px_b"] = pd.cut(t.price, [0, 5, 10, 20, 50, np.inf], labels=False)
    cell = t.groupby(["adr_q", "px_b"])
    for k in ("tu", "td", "w", "l"):
        t["e_" + k] = cell[k].transform("mean")

    t["spread_adr"] = t.spread / adr
    t["above_top_adr"] = (t.close_adj / t.top - 1) / adr
    t["stop_room"] = t.close_adj / t.s21 - 1
    lp = ((t.spread_adr <= MAX_SPREAD) & (t.spread <= 0.5 * t.spread_prev) & (t.above_top_adr >= -0.5)
          & (t.close_adj > t.s150) & t.rise10.astype(bool) & t.rise21.astype(bool)
          & t.flat50.astype(bool) & t.flat150.astype(bool)).fillna(False)
    t["lp"] = lp

    # Group launch: 3+ launchpads among the industry's top 10 RS names.
    g = t[t.industry.notna() & ~t.industry.isin(["Shell Companies", "n/a"])]
    size = g.groupby(["date", "industry"]).ticker.transform("size")
    g = g[size >= 5]
    g = g.assign(rk=g.groupby(["date", "industry"]).rs_rating.rank(ascending=False, method="first"))
    top10 = g[g.rk <= 10]
    cnt = top10.groupby(["date", "industry"]).lp.sum().rename("lp_top10").reset_index()
    t = t.merge(cnt, on=["date", "industry"], how="left")
    t = t.merge(top10[["date", "ticker"]].assign(in_top10=True), on=["date", "ticker"], how="left")
    t["in_top10"] = t.in_top10.fillna(False).astype(bool)
    group_launch = (t.lp_top10 >= 3).fillna(False)

    leader = ((t.rs_rating >= 90) & (t.dots_20 >= 1) & (t.pct_from_52w_high >= -0.15)
              & (t.above_50 == 1) & (t.sma50_rising == 1))
    up = t.spy_above_200 == 1
    hi = t.pct_from_52w_high
    ndates = t.date.nunique()
    rows = []

    def add(group, name, mask):
        x = t[mask.fillna(False)]
        if len(x) < 150:
            return
        row = {"key": re.sub(r"[^a-z0-9]+", "_", f"{group} {name}".lower().replace("+", " plus ")).strip("_"),
               "order": len(rows), "group": group, "trait": name, "n": int(len(x)),
               "tickers": int(x.ticker.nunique()), "per_day": float(len(x) / ndates),
               "stop_room_med": float(x.stop_room.median()),
               "trend_up_raw": float(x.tu.mean()), "trend_down_raw": float(x.td.mean()),
               "win_raw": float(x.w.mean())}
        for period, pm in [("", x.date.notna()), ("_train", x.date <= TRAIN_END), ("_test", x.date > TRAIN_END)]:
            y = x[pm]
            for k, nm in (("tu", "up_adj"), ("td", "down_adj"), ("w", "win_adj"), ("l", "lose_adj")):
                row[nm + period] = float(y[k].sum() / y["e_" + k].sum()) if len(y) and y["e_" + k].sum() > 0 else None
        (row["up_lo"], row["up_hi"], row["down_lo"], row["down_hi"],
         row["win_lo"], row["win_hi"]) = ticker_boot(x)
        rows.append(row)

    add("Baseline", "All tradable stocks", t.price > 0)
    add("Baseline", "Leaders (your screen)", leader)
    add("Launchpad", "All launchpads", lp)
    add("Launchpad", "Launchpad, SPY above 200-day", lp & up)
    add("Launchpad", "Launchpad, SPY below 200-day", lp & ~up)
    add("Distance from 52-week high", "Within 15% of high", lp & (hi >= -0.15))
    add("Distance from 52-week high", "15-30% off high", lp & hi.between(-0.30, -0.15, inclusive="left"))
    add("Distance from 52-week high", "30-50% off high (Stage 1 to 2)", lp & hi.between(-0.50, -0.30, inclusive="left"))
    add("Distance from 52-week high", "More than 50% off high", lp & (hi < -0.50))
    add("Personality (ADR20)", "ADR under 3.5% (tight and orderly)", lp & (t.adr_20 < 3.5))
    add("Personality (ADR20)", "ADR 3.5-7% (in between)", lp & t.adr_20.between(3.5, 7, inclusive="left"))
    add("Personality (ADR20)", "ADR 7%+ (wide and loose)", lp & (t.adr_20 >= 7))
    add("Relative strength", "Launchpad, RS 80+", lp & (t.rs_rating >= 80))
    add("Relative strength", "Launchpad, RS 50-80", lp & t.rs_rating.between(50, 80, inclusive="left"))
    add("Relative strength", "Launchpad, RS below 50", lp & (t.rs_rating < 50))
    add("Relative strength", "Launchpad + leader", lp & leader)
    add("Relative strength", "Leader without launchpad", leader & ~lp)
    add("Group", "Launchpad in a group launch (3+ in industry top 10)", lp & t.in_top10 & group_launch)
    add("Group", "Launchpad in industry top 10, no group launch", lp & t.in_top10 & ~group_launch)
    add("Group", "Launchpad outside industry top 10", lp & ~t.in_top10)
    add("Stop room", "Close within 1% of the 21-day SMA", lp & t.stop_room.between(-0.01, 0.01))
    add("Stop room", "Close 1-3% above the 21-day SMA", lp & t.stop_room.between(0.01, 0.03, inclusive="right"))
    add("Stop room", "Close 3%+ above the 21-day SMA", lp & (t.stop_room > 0.03))
    add("Combined", "Launchpad, RS 80+, ADR under 7%, SPY above 200-day",
        lp & (t.rs_rating >= 80) & (t.adr_20 < 7) & up)
    add("Combined", "Launchpad, RS 80+, volume dry-up (5-day < 0.7x 50-day)",
        lp & (t.rs_rating >= 80) & (t.vol_ratio_5_50 < 0.7))

    meta = [{"label": "launchpads.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "snapshots every 2 sessions (features.py STEP=2) + research-data closes, built 2026-12-03"},
            {"label": "Note", "value": "up_adj/down_adj = 3-ADR runs up/down within 10 sessions vs volatility-matched stocks; "
                                       "win_adj/lose_adj = +50% / -30% within 40 sessions vs the same control."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "launchpads.json"), "w"))
    pd.set_option("display.width", 260)
    print(pd.DataFrame(rows)[["group", "trait", "n", "tickers", "per_day", "stop_room_med", "up_adj", "up_lo", "up_hi",
                              "down_adj", "win_adj", "win_lo", "win_hi", "lose_adj", "up_adj_train", "up_adj_test",
                              "win_adj_train", "win_adj_test"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
