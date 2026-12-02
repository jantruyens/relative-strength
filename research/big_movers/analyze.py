"""Lift tables: which pre-move characteristics change the odds of a big move?

Usage: python research/big_movers/analyze.py SNAPSHOTS_PARQUET OUT_DIR

For every feature bucket:
  win_rate   share of snapshots that hit +50% (max close) within 40 days
  win_lift   win_rate / base win_rate of the same universe
  lose_rate  share that hit -30% (min close) within 40 days
  lose_lift  same, vs base
  med_ret    median close-to-close return after 40 days
  mean_ret   mean 40-day return, clipped at -100%/+300% so one squeeze can't own it
A bucket that raises win_lift AND lose_lift equally is volatility, not edge.
"""
import os
import sys

import numpy as np
import pandas as pd

TRADABLE_MIN_PRICE = 3.0       # USD
TRADABLE_MIN_DVOL_M = 3.0      # 50-day average dollar volume, $M

INF = np.inf
BINS = {
    "price": [0, 1, 2, 5, 10, 20, 50, INF],
    "mcap_m_approx": [0, 50, 300, 2000, 10000, INF],
    "dollar_vol_50_m": [0, 1, 3, 10, 30, 100, INF],
    "adr_20": [0, 2, 3, 4, 5, 7, 10, INF],
    "rs_rating": [0, 50, 70, 80, 90, 95, 100],
    "rs_1m_rank": [0, 50, 70, 80, 90, 95, 100],
    "rs_3m_rank": [0, 50, 70, 80, 90, 95, 100],
    "pct_from_52w_high": [-1.01, -0.5, -0.3, -0.15, -0.05, 0.01],
    "range_20_pct": [0, 10, 15, 20, 30, 50, INF],
    "vol_ratio_5_50": [0, 0.5, 0.8, 1.2, 2, 4, INF],
    "dots_20": [-0.5, 0.5, 2.5, 5.5, 21],
    "before_price_dots_20": [-0.5, 0.5, 2.5, 21],
    "ep9m_20": [-0.5, 0.5, 1.5, 21],
    "ep9m_252": [-0.5, 0.5, 2.5, 5.5, 253],
    "days_to_cover": [0, 1, 2, 3, 5, 10, INF],
    "si_pct_shares_approx": [0, 0.02, 0.05, 0.10, 0.20, 0.30, INF],
    "si_change": [-INF, -0.25, -0.05, 0.05, 0.25, 1, INF],
}
FLAGS = ["above_50", "above_200", "sma50_rising", "young", "spy_above_50", "spy_above_200"]


def bucket_table(df, feature, base_win, base_lose):
    if feature in BINS:
        key = pd.cut(df[feature], BINS[feature], right=False)
    else:
        key = df[feature].astype("object").where(df[feature].notna(), "n/a")
    g = df.groupby(key, observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "tickers": g.ticker.nunique(),
        "win_rate": g.winner.mean(),
        "lose_rate": g.loser.mean(),
        "med_ret": g.fwd_ret_40.median(),
        "mean_ret": g.fwd_ret_40.apply(lambda s: s.clip(-1, 3).mean()),
    })
    out["win_lift"] = out.win_rate / base_win
    out["lose_lift"] = out.lose_rate / base_lose
    out.index = out.index.astype(str)
    out.index.name = "bucket"
    out.insert(0, "feature", feature)
    return out.reset_index()


def lift_tables(df):
    base_win, base_lose = df.winner.mean(), df.loser.mean()
    parts = [bucket_table(df, f, base_win, base_lose) for f in list(BINS) + FLAGS + ["sector"] if f in df]
    return pd.concat(parts, ignore_index=True), base_win, base_lose


def screens(df):
    """The user's own screens vs the base rate."""
    s = {
        "all (tradable)": pd.Series(True, index=df.index),
        "RS >= 90": df.rs_rating >= 90,
        "RS >= 90 & within 15% of 52w high": (df.rs_rating >= 90) & (df.pct_from_52w_high >= -0.15),
        "RS >= 90 & blue dot in 20d": (df.rs_rating >= 90) & (df.dots_20 >= 1),
        "RS >= 90 & dot 20d & within 15% & above rising 50": (df.rs_rating >= 90) & (df.dots_20 >= 1)
            & (df.pct_from_52w_high >= -0.15) & (df.above_50 == 1) & (df.sma50_rising == 1),
        "before-price dot in 20d": df.before_price_dots_20 >= 1,
        "9M EP in 20d": df.ep9m_20 >= 1,
        "9M EP in 20d & RS >= 80": (df.ep9m_20 >= 1) & (df.rs_rating >= 80),
        "days to cover >= 5": df.days_to_cover >= 5,
        "short >= 20% of shares": df.si_pct_shares_approx >= 0.20,
        "short >= 20% & RS >= 80": (df.si_pct_shares_approx >= 0.20) & (df.rs_rating >= 80),
        "ADR >= 5": df.adr_20 >= 5,
        "ADR >= 5 & RS >= 90 & dot 20d": (df.adr_20 >= 5) & (df.rs_rating >= 90) & (df.dots_20 >= 1),
        "young (< 1y listed) & RS >= 80": (df.young == 1) & (df.rs_rating >= 80),
    }
    base_win, base_lose = df.winner.mean(), df.loser.mean()
    rows = []
    for name, mask in s.items():
        sub = df[mask.fillna(False)]
        rows.append({"screen": name, "n": len(sub), "tickers": sub.ticker.nunique(),
                     "win_rate": sub.winner.mean(), "win_lift": sub.winner.mean() / base_win,
                     "lose_rate": sub.loser.mean(), "lose_lift": sub.loser.mean() / base_lose,
                     "med_ret": sub.fwd_ret_40.median(),
                     "mean_ret": sub.fwd_ret_40.clip(-1, 3).mean()})
    return pd.DataFrame(rows)


def by_year(df, mask_name, mask):
    g = df.assign(year=df.date.dt.year, hit=mask.fillna(False))
    rows = []
    for year, sub in g.groupby("year"):
        base = sub.winner.mean()
        sel = sub[sub.hit]
        rows.append({"screen": mask_name, "year": year, "n": len(sel), "base_win": base,
                     "win_rate": sel.winner.mean(), "win_lift": sel.winner.mean() / base,
                     "lose_lift": sel.loser.mean() / sub.loser.mean()})
    return pd.DataFrame(rows)


def winner_profile(df):
    cols = ["price", "mcap_m_approx", "dollar_vol_50_m", "adr_20", "rs_rating", "rs_1m_rank",
            "pct_from_52w_high", "range_20_pct", "vol_ratio_5_50", "dots_20", "ep9m_20",
            "days_to_cover", "si_pct_shares_approx", "listed_bars"]
    cols = [c for c in cols if c in df]
    return pd.DataFrame({
        "winners_median": df[df.winner][cols].median(),
        "losers_median": df[df.loser][cols].median(),
        "everyone_median": df[cols].median(),
    })


def main(path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_parquet(path)
    for col in ["above_50", "above_200", "sma50_rising", "spy_above_50", "spy_above_200", "young"]:
        if col in df:
            df[col] = df[col].astype(float)
    tradable = df[(df.price >= TRADABLE_MIN_PRICE) & (df.dollar_vol_50_m >= TRADABLE_MIN_DVOL_M)]
    print(f"all: {len(df):,} snapshots, win {df.winner.mean():.2%}, lose {df.loser.mean():.2%}")
    print(f"tradable (price >= ${TRADABLE_MIN_PRICE:g}, $vol >= ${TRADABLE_MIN_DVOL_M:g}M): "
          f"{len(tradable):,}, win {tradable.winner.mean():.2%}, lose {tradable.loser.mean():.2%}")
    for name, frame in [("all", df), ("tradable", tradable)]:
        lifts, _, _ = lift_tables(frame)
        lifts.to_csv(f"{out_dir}/lift_{name}.csv", index=False)
    screens(tradable).to_csv(f"{out_dir}/screens_tradable.csv", index=False)
    yearly = pd.concat([
        by_year(tradable, "RS >= 90 & dot 20d", (tradable.rs_rating >= 90) & (tradable.dots_20 >= 1)),
        by_year(tradable, "ADR >= 5", tradable.adr_20 >= 5),
        by_year(tradable, "short >= 20% of shares", tradable.si_pct_shares_approx >= 0.20),
        by_year(tradable, "9M EP in 20d", tradable.ep9m_20 >= 1),
    ])
    yearly.to_csv(f"{out_dir}/screens_by_year.csv", index=False)
    winner_profile(tradable).to_csv(f"{out_dir}/profile_tradable.csv")
    print("done")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
