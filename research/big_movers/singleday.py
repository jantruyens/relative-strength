"""Single-day moves: what comes before a +4% to +20% day?

Usage: python research/big_movers/singleday.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR

Up day   = a session that closes +4% to +20% vs the previous close.
Down day = a session that closes -4% or worse.
Measured for the next session (up1/down1) and for any of the next 5 sessions
(up5/down5), from each snapshot. Tradable universe and volatility control as
in report.py: each trait is compared with stocks of the same ADR quantile and
price band. 95% intervals resample whole tickers.
Writes singleday_volatility.json and singleday_traits.json.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

UP_MIN, UP_MAX, DOWN = 0.04, 0.20, -0.04
CODE = open(os.path.abspath(__file__), encoding="utf-8").read()


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def labels(close, snap_dates):
    daily = close / close.shift(1) - 1
    up = ((daily >= UP_MIN) & (daily <= UP_MAX)).astype(float).where(daily.notna())
    dn = (daily <= DOWN).astype(float).where(daily.notna())
    out = {"up1": up.shift(-1), "down1": dn.shift(-1),
           "up5": pd.concat([up.shift(-k) for k in range(1, 6)], keys=range(5)).groupby(level=1).max(),
           "down5": pd.concat([dn.shift(-k) for k in range(1, 6)], keys=range(5)).groupby(level=1).max()}
    frames = []
    for name, f in out.items():
        x = f.reindex(snap_dates).stack().rename(name).reset_index()
        x.columns = ["date", "ticker", name]
        frames.append(x.set_index(["date", "ticker"]))
    lab = pd.concat(frames, axis=1).reset_index()
    lab["date"] = lab.date.astype("datetime64[ns]")
    return lab


def write(out_dir, name, rows, note):
    meta = [{"label": "singleday.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "close.parquet (research-data, built 2026-12-02) + snapshots.parquet (features.py)"},
            {"label": "Note", "value": note}]
    clean = json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4))
    json.dump({"rows": clean, "meta": meta}, open(os.path.join(out_dir, name + ".json"), "w"))


def main(data_dir, snaps_path, out_dir):
    close = pd.read_parquet(f"{data_dir}/close.parquet")
    close = close[close.SPY.notna()].astype("float64")
    s = pd.read_parquet(snaps_path)
    s["date"] = s.date.astype("datetime64[ns]")
    s = s.merge(labels(close, pd.DatetimeIndex(s.date.unique())), on=["date", "ticker"], how="left")
    d = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3)].dropna(subset=["up1", "down1", "up5", "down5"]).copy()
    for c in ["above_50", "sma50_rising", "spy_above_200", "young"]:
        d[c] = d[c].astype(float)

    bins = [0, 2, 3, 4, 5, 7, 10, np.inf]
    names = ["<2%", "2-3%", "3-4%", "4-5%", "5-7%", "7-10%", "10%+"]
    g = d.groupby(pd.cut(d.adr_20, bins, right=False, labels=names), observed=True)
    write(out_dir, "singleday_volatility",
          [{"adr": str(k), "order": i, "n": len(x), "up1": x.up1.mean(), "down1": x.down1.mean(),
            "up5": x.up5.mean(), "down5": x.down5.mean()} for i, (k, x) in enumerate(g)],
          "Raw chance of a +4..20% day (up) or a -4% day (down) next session (1) or within 5 sessions (5), by ADR.")

    d["adr_q"] = pd.qcut(d.adr_20, 20, labels=False, duplicates="drop")
    d["px_b"] = pd.cut(d.price, [0, 5, 10, 20, 50, np.inf], labels=False)
    for c in ["up1", "down1", "up5", "down5"]:
        d["e_" + c] = d.groupby(["adr_q", "px_b"])[c].transform("mean")
    L = ((d.rs_rating >= 90) & (d.dots_20 >= 1) & (d.pct_from_52w_high >= -0.15)
         & (d.above_50 == 1) & (d.sma50_rising == 1))
    traits = [
        ("RS rating 90+", d.rs_rating >= 90),
        ("Leader", L),
        ("Leader + 9M EP in 20 days", L & (d.ep9m_20 >= 1)),
        ("9M EP in last 20 days", d.ep9m_20 >= 1),
        ("2+ 9M EPs in last 20 days", d.ep9m_20 >= 2),
        ("Within 5% of 52-week high", d.pct_from_52w_high >= -0.05),
        ("Tight 20-day range (10% or less)", d.range_20_pct <= 10),
        ("Volume surge (5-day > 2x 50-day)", d.vol_ratio_5_50 > 2),
        ("Days to cover 5+", d.days_to_cover >= 5),
        ("Short 10%+ of shares (approx.)", d.si_pct_shares_approx >= 0.10),
        ("Market cap under $300M (approx.)", d.mcap_m_approx < 300),
        ("Market cap over $10B (approx.)", d.mcap_m_approx > 10000),
        ("Listed less than 1 year", d.young == 1),
    ]
    rng = np.random.default_rng(5)
    rows = []
    for order, (name, mask) in enumerate(traits):
        x = d[mask.fillna(False)]
        row = {"key": slug(name), "order": order, "trait": name, "n": len(x), "tickers": x.ticker.nunique(),
               "raw_up1": x.up1.mean(), "raw_down1": x.down1.mean()}
        arr = x.groupby("ticker")[["up1", "e_up1", "down1", "e_down1"]].sum().to_numpy()
        boot = np.array([arr[rng.integers(0, len(arr), len(arr))].sum(0) for _ in range(300)])
        tot = arr.sum(0)
        row.update({"up_adj": tot[0] / tot[1], "down_adj": tot[2] / tot[3],
                    "up_lo": np.percentile(boot[:, 0] / boot[:, 1], 2.5), "up_hi": np.percentile(boot[:, 0] / boot[:, 1], 97.5),
                    "down_lo": np.percentile(boot[:, 2] / boot[:, 3], 2.5), "down_hi": np.percentile(boot[:, 2] / boot[:, 3], 97.5)})
        rows.append(row)
    write(out_dir, "singleday_traits", rows,
          "Next-session +4..20% days (up) and -4% days (down) vs volatility-matched stocks. 1.00 = nothing beyond volatility.")
    print(f"{len(d):,} snapshots; wrote singleday json")


if __name__ == "__main__":
    main(*sys.argv[1:4])
