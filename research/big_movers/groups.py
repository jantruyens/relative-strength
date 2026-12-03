"""Industry and sector rank: does a strong group add anything beyond the stock's own RS?

Usage: python research/big_movers/groups.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR
(SNAPSHOTS from features.py with STEP=2.)

Group strength mirrors the user's weekend rotation check (Rotation sheet,
Start tab weights): score = 0.2 x 1-month + 0.4 x 3-month + 0.4 x 6-month
return, using the MEDIAN member's return (equal weight, robust to one wild
stock), for groups with 5+ members that day. Ranked as a percentile per date
(1.0 = strongest). Also: group breadth = share of members with RS >= 80, and
rank change over the past 20 sessions (rotation into the group).
Classification is today's Yahoo sector/industry (small hindsight leak:
companies rarely change industry). Shell companies and unclassified stocks
are left out.

Outcomes, for tradable stocks, compared with stocks of the same volatility
and price band:
  10 sessions: 3-ADR trend run up / down (as excursion.py)
  40 sessions (8 weeks, closer to how fast rotation plays out): 5-ADR run up
  / down by close (fwd_max_40 / fwd_min_40), +50% winners and -30% losers.
Intervals: block bootstrap over dates (group strength is a date-level
condition). Train 2021-2024 / test 2025-2026.
Leader clusters (O'Neil reads a group move from several leaders at once):
for each industry and date, count the tradable leaders (RS 90+, blue dot in
20 sessions, within 15% of the 52-week high, above a rising 50-day). A
leader with 2+ other leaders in its industry = a cluster.
Writes groups.json and groups_cluster.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from marketfilter import outcomes  # noqa: E402

CODE = open(os.path.abspath(__file__), encoding="utf-8").read()
EXCLUDE = {"Shell Companies", "n/a", None}
WEIGHTS = (0.2, 0.4, 0.4)
TRAIN_END = "2024-12-31"
MIN_MEMBERS = 5


def group_scores(s, col):
    x = s[~s[col].isin(EXCLUDE) & s[col].notna()]
    g = x.groupby(["date", col]).agg(m1=("ret_1m", "median"), m3=("ret_3m", "median"), m6=("ret_6m", "median"),
                                     members=("ticker", "size"),
                                     rs80=("rs_rating", lambda r: (r >= 80).mean()))
    g = g[g.members >= MIN_MEMBERS].dropna(subset=["m1", "m3", "m6"])
    g["score"] = WEIGHTS[0] * g.m1 + WEIGHTS[1] * g.m3 + WEIGHTS[2] * g.m6
    g["rank"] = g.groupby(level=0).score.rank(pct=True)
    g["n_groups"] = g.groupby(level=0).score.transform("size")
    g = g.reset_index().sort_values([col, "date"])
    g["rank_chg"] = g.groupby(col)["rank"].diff(10)            # 10 snapshots x 2 sessions = 20 sessions
    return g.rename(columns={"rank": f"{col}_rank", "rs80": f"{col}_breadth", "rank_chg": f"{col}_rank_chg"})[
        ["date", col, f"{col}_rank", f"{col}_breadth", f"{col}_rank_chg", "n_groups"]]


def block_boot(x, cols=("tu", "td"), reps=500, block=10, seed=3):
    """Date-block bootstrap of adjusted up/down lifts for the rows in x."""
    per = x.groupby("date")[[cols[0], "e_" + cols[0], cols[1], "e_" + cols[1]]].sum()
    P = per.to_numpy()
    n = len(P)
    if n < block * 2:
        return [np.nan] * 4
    rng = np.random.default_rng(seed)
    ups, downs = [], []
    for _ in range(reps):
        st = rng.integers(0, n - block, n // block + 1)
        idx = np.concatenate([np.arange(a, a + block) for a in st])[:n]
        t = P[idx].sum(0)
        ups.append(t[0] / t[1])
        downs.append(t[2] / t[3])
    return [np.percentile(ups, 2.5), np.percentile(ups, 97.5), np.percentile(downs, 2.5), np.percentile(downs, 97.5)]


def main(data_dir, snaps_path, out_dir):
    s = pd.read_parquet(snaps_path)
    s["date"] = s.date.astype("datetime64[ns]")
    for col in ("industry", "sector"):
        s = s.merge(group_scores(s, col).drop(columns="n_groups"), on=["date", col], how="left")
    d = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3)].merge(outcomes(data_dir, s), on=["date", "ticker"])
    d = d.dropna(subset=["up", "down", "adr_20"]).copy()
    for c in ["above_50", "sma50_rising", "spy_above_200"]:
        d[c] = d[c].astype(float)
    adr = d.adr_20 / 100
    d["tu"] = (d.up >= 3 * adr).astype(float)
    d["td"] = (d.down <= -3 * adr).astype(float)
    d["h10"] = (d.up >= 0.10).astype(float)
    d["tu40"] = (d.fwd_max_40 >= 5 * adr).astype(float).where(d.fwd_max_40.notna())
    d["td40"] = (d.fwd_min_40 <= -5 * adr).astype(float).where(d.fwd_min_40.notna())
    d["w50"] = d.winner.astype(float)
    d["l30"] = d.loser.astype(float)
    d["adr_q"] = pd.qcut(d.adr_20, 20, labels=False, duplicates="drop")
    d["px_b"] = pd.cut(d.price, [0, 5, 10, 20, 50, np.inf], labels=False)
    cell = d.groupby(["adr_q", "px_b"])
    d["e_tu"] = cell.tu.transform("mean")
    d["e_td"] = cell.td.transform("mean")
    for c in ("tu40", "td40", "w50", "l30"):
        d["e_" + c] = cell[c].transform("mean")

    leader = ((d.rs_rating >= 90) & (d.dots_20 >= 1) & (d.pct_from_52w_high >= -0.15)
              & (d.above_50 == 1) & (d.sma50_rising == 1))
    top_i, bot_i = d.industry_rank >= 0.8, d.industry_rank <= 0.2
    mid_i = d.industry_rank.between(0.2, 0.8, inclusive="neither")
    top_s, bot_s = d.sector_rank >= 0.75, d.sector_rank <= 0.25
    rising = d.industry_rank_chg >= 0.3
    up = d.spy_above_200 == 1
    tests = [
        ("Industry rank", "Top 20% industry", top_i),
        ("Industry rank", "Middle industries", mid_i),
        ("Industry rank", "Bottom 20% industry", bot_i),
        ("Sector rank", "Top 3 sectors", top_s),
        ("Sector rank", "Bottom 3 sectors", bot_s),
        ("Rotation", "Industry rank up 30+ points in 20 sessions", rising),
        ("Rotation", "Industry breadth: 30%+ of members RS 80+", d.industry_breadth >= 0.3),
        ("Beyond the stock's RS", "RS 90+, top 20% industry", (d.rs_rating >= 90) & top_i),
        ("Beyond the stock's RS", "RS 90+, middle industries", (d.rs_rating >= 90) & mid_i),
        ("Beyond the stock's RS", "RS 90+, bottom 20% industry", (d.rs_rating >= 90) & bot_i),
        ("Beyond the stock's RS", "RS below 50, top 20% industry", (d.rs_rating < 50) & top_i),
        ("Beyond the stock's RS", "RS below 50, bottom 20% industry", (d.rs_rating < 50) & bot_i),
        ("Your leader screen", "Leader, top 20% industry", leader & top_i),
        ("Your leader screen", "Leader, middle industries", leader & mid_i),
        ("Your leader screen", "Leader, bottom 20% industry", leader & bot_i),
        ("Your leader screen", "Leader, top industry, SPY above 200-day", leader & top_i & up),
        ("Your leader screen", "Leader, not top industry, SPY above 200-day", leader & ~top_i & d.industry_rank.notna() & up),
    ]
    rows = []
    for order, (group, name, mask) in enumerate(tests):
        x = d[mask.fillna(False)]
        row = {"key": name.lower().replace(" ", "_").replace(",", "").replace("+", "plus").replace("%", "pct").replace(":", ""),
               "order": order, "group": group, "trait": name, "n": int(len(x)), "tickers": int(x.ticker.nunique()),
               "dates": int(x.date.nunique()), "hit10": float(x.h10.mean()), "trend_up_raw": float(x.tu.mean())}
        for period, pm in [("", x.date.notna()), ("_train", x.date <= TRAIN_END), ("_test", x.date > TRAIN_END)]:
            y = x[pm]
            row["up_adj" + period] = float(y.tu.sum() / y.e_tu.sum()) if len(y) else None
            row["down_adj" + period] = float(y.td.sum() / y.e_td.sum()) if len(y) else None
        row["up_lo"], row["up_hi"], row["down_lo"], row["down_hi"] = block_boot(x)
        for period, pm in [("", x.date.notna()), ("_train", x.date <= TRAIN_END), ("_test", x.date > TRAIN_END)]:
            y = x[pm]
            row["up40_adj" + period] = float(y.tu40.sum() / y.e_tu40.sum()) if len(y) else None
            row["down40_adj" + period] = float(y.td40.sum() / y.e_td40.sum()) if len(y) else None
        row["up40_lo"], row["up40_hi"], row["down40_lo"], row["down40_hi"] = block_boot(x, ("tu40", "td40"))
        row["win50_adj"] = float(x.w50.sum() / x.e_w50.sum())
        row["lose30_adj"] = float(x.l30.sum() / x.e_l30.sum())
        rows.append(row)
    meta = [{"label": "groups.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "snapshots every 2 sessions (features.py STEP=2) + research-data highs/lows, built 2026-12-03"},
            {"label": "Note", "value": "up_adj/down_adj = 3-ADR runs up/down within 10 sessions vs volatility-matched stocks. "
                                       "Intervals: block bootstrap over dates."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "groups.json"), "w"))
    # Leader clusters
    d["is_leader"] = leader.astype(int)
    known = d.industry.notna() & ~d.industry.isin(EXCLUDE)
    d["ind_leaders"] = d[known].groupby(["date", "industry"]).is_leader.transform("sum")
    d["others"] = d.ind_leaders - d.is_leader
    mid_rs = d.rs_rating.between(50, 80)
    cl = [
        ("Leaders", "Leader, alone in its industry", leader & (d.others == 0)),
        ("Leaders", "Leader, 1 other leader in industry", leader & (d.others == 1)),
        ("Leaders", "Leader, 2+ other leaders (cluster)", leader & (d.others >= 2)),
        ("Leaders", "Leader, 4+ other leaders", leader & (d.others >= 4)),
        ("Market", "Cluster leader, SPY above 200-day", leader & (d.others >= 2) & up),
        ("Market", "Lone leader, SPY above 200-day", leader & (d.others == 0) & up),
        ("Laggards", "RS 50-80 in an industry with 3+ leaders", mid_rs & ~leader & (d.ind_leaders >= 3)),
        ("Laggards", "RS 50-80 in an industry without leaders", mid_rs & (d.ind_leaders == 0) & known),
    ]
    crow = []
    for order, (group, name, mask) in enumerate(cl):
        x = d[mask.fillna(False)]
        row = {"key": name.lower().replace(" ", "_").replace(",", "").replace("+", "plus").replace("-", "_").replace("(", "").replace(")", ""),
               "order": order, "group": group, "trait": name, "n": int(len(x)), "tickers": int(x.ticker.nunique()),
               "dates": int(x.date.nunique())}
        for period, pm in [("", x.date.notna()), ("_train", x.date <= TRAIN_END), ("_test", x.date > TRAIN_END)]:
            y = x[pm]
            for k, c in (("up", "tu"), ("down", "td"), ("up40", "tu40"), ("down40", "td40")):
                row[f"{k}_adj{period}"] = float(y[c].sum() / y["e_" + c].sum()) if len(y) else None
        row["up_lo"], row["up_hi"], row["down_lo"], row["down_hi"] = block_boot(x)
        row["up40_lo"], row["up40_hi"], row["down40_lo"], row["down40_hi"] = block_boot(x, ("tu40", "td40"))
        row["win50_adj"] = float(x.w50.sum() / x.e_w50.sum())
        crow.append(row)
    json.dump({"rows": json.loads(pd.DataFrame(crow).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "groups_cluster.json"), "w"))
    print(pd.DataFrame(crow)[["trait", "n", "tickers", "up_adj", "up_lo", "up_hi", "down_adj", "up_adj_train", "up_adj_test",
                              "up40_adj", "up40_lo", "up40_hi", "down40_adj", "up40_adj_train", "up40_adj_test",
                              "down40_adj_train", "down40_adj_test", "win50_adj"]].round(3).to_string(index=False))
    # Spearman-style check: does industry rank predict at all, within RS buckets?
    d["rs_b"] = pd.cut(d.rs_rating, [-1, 50, 80, 90, 100], labels=["<50", "50-79", "80-89", "90+"])
    d["ind_q"] = pd.cut(d.industry_rank, [0, 0.2, 0.4, 0.6, 0.8, 1.0], labels=["Q1 bottom", "Q2", "Q3", "Q4", "Q5 top"])
    grid = d.dropna(subset=["ind_q"]).groupby(["rs_b", "ind_q"], observed=True).apply(
        lambda y: pd.Series({"n": len(y), "up_adj": y.tu.sum() / y.e_tu.sum(), "down_adj": y.td.sum() / y.e_td.sum()}))
    json.dump({"rows": json.loads(grid.reset_index().to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "groups_grid.json"), "w"))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows)[["trait", "n", "up_adj", "down_adj", "up40_adj", "up40_lo", "up40_hi", "down40_adj", "down40_lo",
                              "down40_hi", "up40_adj_train", "up40_adj_test", "down40_adj_train", "down40_adj_test",
                              "win50_adj", "lose30_adj"]].round(3).to_string(index=False))
    print(grid.round(3).unstack("ind_q").to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
