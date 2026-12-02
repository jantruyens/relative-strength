"""Volatility-controlled lift tables for the big-mover study dashboard.

Usage: python research/big_movers/report.py SNAPSHOTS_PARQUET OUT_DIR

Question: holding volatility constant, which pre-move characteristics change
the odds of a +50% move (and of a -30% move) within 40 trading days?

Control group: every tradable snapshot gets an EXPECTED win and loss rate =
the rates of all snapshots in its volatility cell (20 ADR quantiles x 5 price
bands). A trait's adjusted lift = actual winners / expected winners among
stocks with that trait. 1.00 = nothing beyond volatility.

Uncertainty: 95% intervals from 500 bootstrap resamples of whole tickers, so a
single stock that runs for months (and shows up in many snapshots) can't make
a trait look reliable on its own.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

MIN_PRICE, MIN_DVOL_M = 3.0, 3.0
BOOT = 500
CODE = open(os.path.abspath(__file__), encoding="utf-8").read()


def load(path):
    df = pd.read_parquet(path)
    t = df[(df.price >= MIN_PRICE) & (df.dollar_vol_50_m >= MIN_DVOL_M)].copy()
    for c in ["above_50", "above_200", "sma50_rising", "spy_above_50", "spy_above_200", "young"]:
        t[c] = t[c].astype(float)
    t["adr_q"] = pd.qcut(t.adr_20, 20, labels=False, duplicates="drop")
    t["px_b"] = pd.cut(t.price, [0, 5, 10, 20, 50, np.inf], labels=False)
    cell = t.groupby(["adr_q", "px_b"])
    t["ret_c"] = t.fwd_ret_40.clip(-1, 3)
    t["exp_win"] = cell.winner.transform("mean")
    t["exp_lose"] = cell.loser.transform("mean")
    t["exp_ret"] = cell.ret_c.transform("mean")
    t = t.dropna(subset=["exp_win", "exp_lose"])
    return df, t


def leader(t):
    return ((t.rs_rating >= 90) & (t.dots_20 >= 1) & (t.pct_from_52w_high >= -0.15)
            & (t.above_50 == 1) & (t.sma50_rising == 1))


def traits(t):
    L = leader(t)
    return [
        ("Relative strength", "RS rating 95-99", t.rs_rating >= 95),
        ("Relative strength", "RS rating 90-94", t.rs_rating.between(90, 94.9)),
        ("Relative strength", "RS rating 80-89", t.rs_rating.between(80, 89.9)),
        ("Relative strength", "RS rating below 50", t.rs_rating < 50),
        ("Relative strength", "Blue dot in last 20 days", t.dots_20 >= 1),
        ("Relative strength", "Before-price dot in last 20 days", t.before_price_dots_20 >= 1),
        ("Trend", "Within 5% of 52-week high", t.pct_from_52w_high >= -0.05),
        ("Trend", "More than 50% below 52-week high", t.pct_from_52w_high < -0.5),
        ("Trend", "Above rising 50-day and above 200-day", (t.above_50 == 1) & (t.sma50_rising == 1) & (t.above_200 == 1)),
        ("Volume", "9M EP in last 20 days", t.ep9m_20 >= 1),
        ("Volume", "2+ 9M EPs in last 20 days", t.ep9m_20 >= 2),
        ("Volume", "Volume surge (5-day avg > 2x 50-day)", t.vol_ratio_5_50 > 2),
        ("Volume", "Volume dry-up (5-day avg < 0.7x 50-day)", t.vol_ratio_5_50 < 0.7),
        ("Short interest", "Days to cover 5+", t.days_to_cover >= 5),
        ("Short interest", "Days to cover 10+", t.days_to_cover >= 10),
        ("Short interest", "Short 10%+ of shares (approx.)", t.si_pct_shares_approx >= 0.10),
        ("Short interest", "Short 20%+ of shares (approx.)", t.si_pct_shares_approx >= 0.20),
        ("Short interest", "Short interest up 25%+ vs prior print", t.si_change >= 0.25),
        ("Size", "Market cap under $300M (approx.)", t.mcap_m_approx < 300),
        ("Size", "Market cap $300M-2B (approx.)", t.mcap_m_approx.between(300, 2000)),
        ("Size", "Market cap over $10B (approx.)", t.mcap_m_approx > 10000),
        ("Other", "Listed less than 1 year", t.young == 1),
        ("Your screens", "Leader: RS 90+, dot, within 15% of high, rising 50", L),
        ("Your screens", "Leader + 9M EP in last 20 days", L & (t.ep9m_20 >= 1)),
        ("Your screens", "Leader + short 10%+ of shares", L & (t.si_pct_shares_approx >= 0.10)),
    ]


def slug(*parts):
    return re.sub(r"[^a-z0-9]+", "_", "_".join(str(p) for p in parts).lower()).strip("_")


def adjusted(sub, rng):
    arr = sub.groupby("ticker")[["winner", "exp_win", "loser", "exp_lose"]].sum().to_numpy(dtype=float)
    k = len(arr)
    boot = np.array([arr[rng.integers(0, k, k)].sum(0) for _ in range(BOOT)])
    tot = arr.sum(0)
    return {
        "win_adj": tot[0] / tot[1], "lose_adj": tot[2] / tot[3],
        "win_lo": np.percentile(boot[:, 0] / boot[:, 1], 2.5), "win_hi": np.percentile(boot[:, 0] / boot[:, 1], 97.5),
        "lose_lo": np.percentile(boot[:, 2] / boot[:, 3], 2.5), "lose_hi": np.percentile(boot[:, 2] / boot[:, 3], 97.5),
    }


def write(out_dir, name, rows, note):
    meta = [{"label": "report.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "snapshots.parquet from features.py (research-data branch, built 2026-12-02)"},
            {"label": "Note", "value": note}]
    clean = json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4))
    json.dump({"rows": clean, "meta": meta}, open(os.path.join(out_dir, f"{name}.json"), "w"))


def main(path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df, t = load(path)
    rng = np.random.default_rng(7)

    write(out_dir, "base", [{
        "universe": "Tradable (price >= $3, 50-day $ volume >= $3M)",
        "snapshots": len(t), "tickers": t.ticker.nunique(),
        "first": str(t.date.min().date()), "last": str(t.date.max().date()),
        "win_rate": t.winner.mean(), "lose_rate": t.loser.mean(),
        "all_snapshots": len(df), "all_win_rate": df.winner.mean(), "all_lose_rate": df.loser.mean(),
    }], "Base rates. Winner = max close within 40 trading days >= +50%. Loser = min close <= -30%.")

    bins = [0, 2, 3, 4, 5, 7, 10, np.inf]
    labels = ["<2%", "2-3%", "3-4%", "4-5%", "5-7%", "7-10%", "10%+"]
    g = t.groupby(pd.cut(t.adr_20, bins, right=False, labels=labels), observed=True)
    write(out_dir, "volatility", [{"adr": str(k), "order": i, "n": len(s), "win_rate": s.winner.mean(),
                                   "lose_rate": s.loser.mean()} for i, (k, s) in enumerate(g)],
          "Raw rates by 20-day average daily range (ADR). No control.")

    rows = []
    for order, (group, name, mask) in enumerate(traits(t)):
        sub = t[mask.fillna(False)]
        if len(sub) < 200:
            continue
        rows.append({"key": slug(name), "order": order, "group": group, "trait": name, "n": len(sub),
                     "tickers": sub.ticker.nunique(), **adjusted(sub, rng),
                     "excess_ret": (sub.ret_c - sub.exp_ret).mean()})
    write(out_dir, "traits", rows, "Volatility-adjusted lifts with 95% ticker-bootstrap intervals. "
          "excess_ret = mean 40-day return (clipped -100%..+300%) minus the mean of its volatility cell.")

    L = leader(t)
    t["regime"] = np.where((t.spy_above_50 == 1) & (t.spy_above_200 == 1), "SPY above 50 & 200-day",
                           np.where(t.spy_above_200 == 1, "SPY above 200, below 50", "SPY below 200-day"))
    reg_rows = []
    for screen, mask in [("Leader", L), ("Leader + 9M EP", L & (t.ep9m_20 >= 1)), ("RS rating 90+", t.rs_rating >= 90)]:
        for ri, regime in enumerate(["SPY above 50 & 200-day", "SPY above 200, below 50", "SPY below 200-day"]):
            sub = t[mask.fillna(False) & (t.regime == regime)]
            reg_rows.append({"key": slug(screen, regime), "screen": screen, "regime": regime, "order": ri, "n": len(sub),
                             "tickers": sub.ticker.nunique(), "dates": sub.date.nunique(), **adjusted(sub, rng),
                             "excess_ret": (sub.ret_c - sub.exp_ret).mean()})
    write(out_dir, "regime", reg_rows, "Same adjusted lifts, split by where SPY closed vs its 50/200-day averages on the snapshot date.")

    yr_rows = []
    for screen, mask in [("Leader", L), ("Leader + 9M EP", L & (t.ep9m_20 >= 1))]:
        for year, sub in t[mask.fillna(False)].groupby(t.date.dt.year):
            yr_rows.append({"key": slug(screen, year), "screen": screen, "year": int(year), "n": len(sub),
                            "win_adj": sub.winner.sum() / sub.exp_win.sum(),
                            "lose_adj": sub.loser.sum() / sub.exp_lose.sum()})
    write(out_dir, "by_year", yr_rows, "Adjusted lifts per calendar year (2021 = Jul-Dec, 2026 = Jan-Oct).")

    snaps = sorted(t.date.unique())
    keep = set(snaps[::4])
    no = t[t.date.isin(keep)]
    check = []
    for group, name, mask in traits(no):
        if group == "Your screens" or name.startswith("RS rating 9"):
            sub = no[mask.fillna(False)]
            check.append({"key": slug(name), "trait": name, "n": len(sub), "win_adj": sub.winner.sum() / sub.exp_win.sum(),
                          "lose_adj": sub.loser.sum() / sub.exp_lose.sum()})
    write(out_dir, "nonoverlap", check, "Robustness: only every 4th snapshot (40 trading days apart), so forward windows don't overlap.")
    print(f"tradable {len(t):,} snapshots; wrote {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
