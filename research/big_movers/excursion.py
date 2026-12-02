"""Upside excursion: which stocks run 4-20%+ up within days, in % and relative to their own noise?

Usage: python research/big_movers/excursion.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR

Assumes the entry is solved (user's intraday trigger with a ~1% stop), so this
measures the move AVAILABLE after a snapshot, not a trade:
  up_N   = highest high in the next N sessions / snapshot close - 1
  down_N = lowest low in the next N sessions / snapshot close - 1
Thresholds in % (4/10/20, what the user trades for) and in ADR multiples
(3 ADRs = the stock trended, rather than thrashed). Down side is context: a
stock that drifts down hits any stop, however precise the entry.
Each trait is compared with stocks of the same volatility and price band, as
in report.py. 95% intervals resample whole tickers.
Writes excursion_volatility.json and excursion_traits.json.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HORIZONS = [5, 10, 20]
PCTS = [0.04, 0.10, 0.20]
ADR_MULT = 3
CODE = open(os.path.abspath(__file__), encoding="utf-8").read()


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def excursions(data_dir, snap_dates):
    close = pd.read_parquet(f"{data_dir}/close.parquet")
    keep = close.SPY.notna()
    close = close[keep].astype("float64")
    high = pd.read_parquet(f"{data_dir}/high.parquet").reindex_like(close).astype("float64")
    low = pd.read_parquet(f"{data_dir}/low.parquet").reindex_like(close).astype("float64")
    pos = close.index.searchsorted(snap_dates)
    ok = pos + max(HORIZONS) < len(close)
    pos, snap_dates = pos[ok], snap_dates[ok]
    C, H, L = close.to_numpy(), high.to_numpy(), low.to_numpy()
    out = {}
    for n in HORIZONS:
        hi = np.nanmax(np.stack([H[pos + k] for k in range(1, n + 1)]), axis=0)
        lo = np.nanmin(np.stack([L[pos + k] for k in range(1, n + 1)]), axis=0)
        out[f"up_{n}"] = hi / C[pos] - 1
        out[f"down_{n}"] = lo / C[pos] - 1
    frames = []
    for name, arr in out.items():
        f = pd.DataFrame(arr, index=snap_dates, columns=close.columns).stack().rename(name)
        frames.append(f)
    ex = pd.concat(frames, axis=1).reset_index()
    ex.columns = ["date", "ticker"] + list(out)
    ex["date"] = ex.date.astype("datetime64[ns]")
    return ex


def write(out_dir, name, rows, note):
    meta = [{"label": "excursion.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "close/high/low.parquet (research-data, built 2026-12-02) + snapshots.parquet (features.py)"},
            {"label": "Note", "value": note}]
    clean = json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4))
    json.dump({"rows": clean, "meta": meta}, open(os.path.join(out_dir, name + ".json"), "w"))


def main(data_dir, snaps_path, out_dir):
    s = pd.read_parquet(snaps_path)
    s["date"] = s.date.astype("datetime64[ns]")
    with np.errstate(all="ignore"):
        ex = excursions(data_dir, pd.DatetimeIndex(np.sort(s.date.unique())))
    d = s.merge(ex, on=["date", "ticker"])
    d = d[(d.price >= 3) & (d.dollar_vol_50_m >= 3)].dropna(subset=["up_10", "down_10", "adr_20"]).copy()
    for c in ["above_50", "sma50_rising", "spy_above_200", "young"]:
        d[c] = d[c].astype(float)
    adr = d.adr_20 / 100
    for n in HORIZONS:
        for p in PCTS:
            d[f"hit{int(p * 100)}_{n}"] = (d[f"up_{n}"] >= p).astype(float)
        d[f"trend_up_{n}"] = (d[f"up_{n}"] >= ADR_MULT * adr).astype(float)
        d[f"trend_down_{n}"] = (d[f"down_{n}"] <= -ADR_MULT * adr).astype(float)
    d["up_adr_10"] = d.up_10 / adr
    d["down_adr_10"] = -d.down_10 / adr

    bins = [0, 2, 3, 4, 5, 7, 10, np.inf]
    names = ["<2%", "2-3%", "3-4%", "4-5%", "5-7%", "7-10%", "10%+"]
    g = d.groupby(pd.cut(d.adr_20, bins, right=False, labels=names), observed=True)
    write(out_dir, "excursion_volatility", [{
        "adr": str(k), "order": i, "n": len(x),
        "hit4_10": x.hit4_10.mean(), "hit10_10": x.hit10_10.mean(), "hit20_10": x.hit20_10.mean(),
        "trend_up_10": x.trend_up_10.mean(), "trend_down_10": x.trend_down_10.mean(),
        "median_up_10": x.up_10.median(), "median_down_10": x.down_10.median(),
    } for i, (k, x) in enumerate(g)], "Upside available within 10 sessions by ADR band: % thresholds and 3-ADR runs up/down.")

    d["adr_q"] = pd.qcut(d.adr_20, 20, labels=False, duplicates="drop")
    d["px_b"] = pd.cut(d.price, [0, 5, 10, 20, 50, np.inf], labels=False)
    cell = d.groupby(["adr_q", "px_b"])
    for c in ["hit10_10", "trend_up_10", "trend_down_10"]:
        d["e_" + c] = cell[c].transform("mean")
    L = ((d.rs_rating >= 90) & (d.dots_20 >= 1) & (d.pct_from_52w_high >= -0.15)
         & (d.above_50 == 1) & (d.sma50_rising == 1))
    up = d.spy_above_200 == 1
    traits = [
        ("All tradable stocks", d.price > 0),
        ("ADR 5%+", d.adr_20 >= 5),
        ("RS rating 90+", d.rs_rating >= 90),
        ("RS rating below 50", d.rs_rating < 50),
        ("Leader", L),
        ("Leader, SPY above 200-day", L & up),
        ("Leader, SPY below 200-day", L & ~up),
        ("Leader + 9M EP in 20 days", L & (d.ep9m_20 >= 1)),
        ("9M EP in last 20 days", d.ep9m_20 >= 1),
        ("Before-price dot in last 20 days", d.before_price_dots_20 >= 1),
        ("Within 5% of 52-week high", d.pct_from_52w_high >= -0.05),
        ("Tight 20-day range (10% or less)", d.range_20_pct <= 10),
        ("Volume surge (5-day > 2x 50-day)", d.vol_ratio_5_50 > 2),
        ("Days to cover 5+", d.days_to_cover >= 5),
        ("Short 10%+ of shares (approx.)", d.si_pct_shares_approx >= 0.10),
        ("Market cap under $2B (approx.)", d.mcap_m_approx < 2000),
        ("Market cap over $10B (approx.)", d.mcap_m_approx > 10000),
        ("Listed less than 1 year", d.young == 1),
    ]
    rng = np.random.default_rng(9)
    rows = []
    for order, (name, mask) in enumerate(traits):
        x = d[mask.fillna(False)]
        arr = x.groupby("ticker")[["trend_up_10", "e_trend_up_10", "trend_down_10", "e_trend_down_10"]].sum().to_numpy()
        boot = np.array([arr[rng.integers(0, len(arr), len(arr))].sum(0) for _ in range(300)])
        tot = arr.sum(0)
        rows.append({
            "key": slug(name), "order": order, "trait": name, "n": len(x), "tickers": x.ticker.nunique(),
            "hit4_5": x.hit4_5.mean(), "hit4_10": x.hit4_10.mean(), "hit10_10": x.hit10_10.mean(),
            "hit20_10": x.hit20_10.mean(), "hit20_20": x.hit20_20.mean(),
            "median_up_10": x.up_10.median(), "median_down_10": x.down_10.median(),
            "trend_up_raw": x.trend_up_10.mean(), "trend_down_raw": x.trend_down_10.mean(),
            "up_adj": tot[0] / tot[1], "down_adj": tot[2] / tot[3],
            "up_lo": np.percentile(boot[:, 0] / boot[:, 1], 2.5), "up_hi": np.percentile(boot[:, 0] / boot[:, 1], 97.5),
            "down_lo": np.percentile(boot[:, 2] / boot[:, 3], 2.5), "down_hi": np.percentile(boot[:, 2] / boot[:, 3], 97.5),
            "hit10_adj": x.hit10_10.sum() / x.e_hit10_10.sum(),
        })
    write(out_dir, "excursion_traits", rows,
          "hitX_N = share whose high reached +X% within N sessions. up_adj/down_adj = 3-ADR runs up/down within 10 sessions "
          "vs volatility-matched stocks. hit10_adj = +10% within 10 sessions vs volatility-matched stocks.")
    print(f"{len(d):,} snapshots; wrote excursion json")


if __name__ == "__main__":
    main(*sys.argv[1:4])
