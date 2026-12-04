"""Point-in-time snapshot features + forward labels for the big-mover study.

Usage: python research/big_movers/features.py DATA_DIR OUT_PARQUET

One row per (snapshot date, ticker). Snapshots every STEP trading days.
Every feature uses data up to and including the snapshot close only.
Labels look 40 trading days (~8 weeks) ahead.

Split handling: Yahoo prices are split-adjusted. Ratios (returns, distance
from highs, RS) are unaffected. Price LEVEL and raw volume are rebuilt with
the cumulative split factor after the snapshot date, so a stock that later
did a 1:10 reverse split shows the $0.80 it actually traded at, not $8.
"""
import sys

import numpy as np
import pandas as pd

STEP = int(__import__("os").environ.get("STEP", 10))   # trading days between snapshots (default ~biweekly)
HORIZON = 40               # forward window, trading days (~8 weeks)
WIN_PCT = 0.50             # winner: max close in window >= +50%
LOSE_PCT = -0.30           # loser: min close in window <= -30%
FIRST_SNAPSHOT = __import__("os").environ.get("FIRST_SNAPSHOT", "2021-07-01")
SI_LAG_DAYS = 14           # FINRA publishes ~7 business days after settlement
EP_VOL = 8_900_000         # "9 million EP"


def split_factor(splits, dates, tickers):
    """factor[t, x] = product of split ratios of x strictly after t.

    raw_price = adj_price * factor ; raw_volume = adj_volume / factor ;
    adj_shares = raw_shares * factor.
    """
    f = pd.DataFrame(1.0, index=dates, columns=tickers)
    for row in splits.itertuples(index=False):
        if row.ticker in f.columns and row.ratio > 0:
            f.loc[f.index < row.date, row.ticker] *= row.ratio
    return f


def factor_at(factor, when, tickers_col):
    """Split factor of each (date, ticker) pair; NaN where the date is missing."""
    fac = factor.to_numpy()
    when = pd.to_datetime(pd.Series(when)).astype("datetime64[ns]").to_numpy()
    has = ~pd.isna(when)
    rows = factor.index.searchsorted(when, side="right") - 1
    cols = factor.columns.get_indexer(tickers_col)
    out = np.full(len(cols), np.nan)
    ok = has & (rows >= 0) & (cols >= 0)
    out[ok] = fac[rows[ok], cols[ok]]
    return out


def pct_rank(frame):
    """Cross-sectional percentile 0-99 per date (like an RS rating)."""
    return (frame.rank(axis=1, pct=True) * 99).round()


def window_base(close, n):
    """close n bars ago; for young tickers the first available close (repo behaviour)."""
    first = close.apply(lambda s: s.loc[s.first_valid_index()] if s.first_valid_index() is not None else np.nan)
    base = close.shift(n)
    listed = close.notna().cumsum()
    young = (listed <= n) & close.notna()
    return base.where(~young, pd.DataFrame(np.broadcast_to(first.values, close.shape), index=close.index, columns=close.columns))


def forward_extreme(close, horizon, how):
    rev = close.iloc[::-1]
    roll = getattr(rev.rolling(horizon, min_periods=int(horizon * 0.75)), how)()
    return roll.iloc[::-1].shift(-1)


def build(data_dir):
    close = pd.read_parquet(f"{data_dir}/close.parquet")
    high = pd.read_parquet(f"{data_dir}/high.parquet").reindex_like(close)
    low = pd.read_parquet(f"{data_dir}/low.parquet").reindex_like(close)
    vol = pd.read_parquet(f"{data_dir}/volume.parquet").reindex_like(close)
    splits = pd.read_parquet(f"{data_dir}/splits.parquet")
    uni = pd.read_parquet(f"{data_dir}/universe.parquet").set_index("ticker")
    try:
        si = pd.read_parquet(f"{data_dir}/short_interest.parquet")
    except Exception:
        si = pd.DataFrame(columns=["ticker", "settlement_date", "short_shares", "days_to_cover"])

    spy, gspc = close.pop("SPY"), close.pop("^GSPC")
    # Index/ETF columns (QQQ, ONEQ, ...) are market data, not stocks: keep only the universe.
    stocks = [c for c in close.columns if c in set(uni.index)]
    close = close[stocks]
    for frame in (high, low, vol):
        frame.drop(columns=[c for c in frame.columns if c not in set(stocks)], inplace=True)
    keep = spy.notna()
    close, high, low, vol, spy, gspc = (x.loc[keep] for x in (close, high, low, vol, spy, gspc))
    close = close.astype("float64")
    tickers, dates = close.columns, close.index

    idx = np.arange(len(dates))
    to_end = __import__("os").environ.get("SNAP_TO_END") == "1"   # recent snapshots without forward labels
    eligible = (dates >= pd.Timestamp(FIRST_SNAPSHOT)) & ((idx < len(dates) - HORIZON) | to_end)
    snaps = dates[eligible][::STEP]
    print(f"{len(tickers)} tickers, {len(dates)} days, {len(snaps)} snapshots "
          f"{snaps[0].date()} .. {snaps[-1].date()}", flush=True)

    feats = {}

    def take(name, frame):
        feats[name] = frame.reindex(snaps).to_numpy(dtype="float64")

    factor = split_factor(splits, dates, tickers)
    take("close_adj", close)
    take("price", close * factor)
    raw_vol = vol / factor
    take("listed_bars", close.notna().cumsum())

    dv = (close * vol).rolling(50, min_periods=40).mean() / 1e6
    take("dollar_vol_50_m", dv)
    take("adr_20", ((high / low - 1) * 100).rolling(20, min_periods=15).mean())
    for n, name in [(21, "ret_1m"), (63, "ret_3m"), (126, "ret_6m"), (252, "ret_12m")]:
        take(name, close / close.shift(n) - 1)

    strength = sum(w * (close / window_base(close, n) - 1)
                   for w, n in [(0.4, 63), (0.2, 126), (0.2, 189), (0.2, 252)])
    take("rs_rating", pct_rank(strength))
    take("rs_1m_rank", pct_rank(close / window_base(close, 21) - 1))
    take("rs_3m_rank", pct_rank(close / window_base(close, 63) - 1))

    hi52 = high.rolling(252, min_periods=1).max()
    take("pct_from_52w_high", close / hi52 - 1)
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    take("above_50", (close > sma50).where(sma50.notna()))
    take("above_200", (close > sma200).where(sma200.notna()))
    take("sma50_rising", (sma50 > sma50.shift(10)).where(sma50.shift(10).notna()))
    take("vol_ratio_5_50", vol.rolling(5, min_periods=5).mean() / vol.rolling(50, min_periods=40).mean())
    take("range_20_pct", (high.rolling(20, min_periods=15).max() / low.rolling(20, min_periods=15).min() - 1) * 100)

    line = close.div(gspc, axis=0)
    dot = line.eq(line.rolling(250, min_periods=1).max()) & line.notna()
    before = dot & high.lt(high.rolling(250, min_periods=1).max())   # repo: RS high, price not
    take("blue_dot", dot.where(close.notna()))
    take("before_price_dot", before.where(close.notna()))
    take("dots_20", dot.astype(float).rolling(20, min_periods=1).sum().where(close.notna()))
    take("before_price_dots_20", before.astype(float).rolling(20, min_periods=1).sum().where(close.notna()))

    ep = (close / close.shift(1) >= 1.04) & (raw_vol > raw_vol.shift(1)) & (raw_vol >= EP_VOL)
    take("ep9m_20", ep.astype(float).rolling(20, min_periods=1).sum().where(close.notna()))
    take("ep9m_252", ep.astype(float).rolling(252, min_periods=1).sum().where(close.notna()))
    # Relative EP: same +4% day, volume >= 3x its own prior 50-day average (no absolute share floor).
    # Catches expensive / low-float leaders that can never print 9M shares (e.g. GRDN, ~650k a day).
    avg50_prev = raw_vol.rolling(50, min_periods=40).mean().shift(1)
    ep_rel = (close / close.shift(1) >= 1.04) & (raw_vol > raw_vol.shift(1)) & (raw_vol >= 3 * avg50_prev)
    take("ep_rel_20", ep_rel.astype(float).rolling(20, min_periods=1).sum().where(close.notna()))

    shares_now = uni["shares_out_now"].reindex(tickers).to_numpy(dtype="float64")
    feats["mcap_m_approx"] = feats["close_adj"] * shares_now / 1e6
    feats["mcap_m_approx"][feats["mcap_m_approx"] > 6_000_000] = np.nan   # > $6T = bad share count

    # Labels
    fmax = forward_extreme(close, HORIZON, "max")
    fmin = forward_extreme(close, HORIZON, "min")
    take("fwd_max_40", fmax / close - 1)
    take("fwd_min_40", fmin / close - 1)
    take("fwd_ret_40", close.shift(-HORIZON) / close - 1)

    n_s, n_t = len(snaps), len(tickers)
    df = pd.DataFrame({k: v.reshape(-1) for k, v in feats.items()})
    df.insert(0, "ticker", np.tile(tickers.to_numpy(), n_s))
    df.insert(0, "date", np.repeat(snaps.to_numpy(), n_t))
    df = df[df.close_adj.notna() & (df.fwd_max_40.notna() | to_end)].reset_index(drop=True)

    # Market regime (same for all tickers on a date)
    spy_sma50 = spy.rolling(50).mean()
    spy_sma200 = spy.rolling(200).mean()
    regime = pd.DataFrame({
        "spy_above_50": (spy > spy_sma50).reindex(snaps),
        "spy_above_200": (spy > spy_sma200).reindex(snaps),
        "spy_ret_1m": (spy / spy.shift(21) - 1).reindex(snaps),
    })
    df = df.join(regime, on="date")

    # Short interest: latest print that was PUBLIC by the snapshot date.
    if len(si):
        si = si.sort_values("settlement_date").copy()
        si["settlement_date"] = si.settlement_date.astype("datetime64[ns]")
        si["public_date"] = (si.settlement_date + pd.Timedelta(days=SI_LAG_DAYS)).astype("datetime64[ns]")
        si["prev_short"] = si.groupby("ticker").short_shares.shift(1)
        si["si_change"] = si.short_shares / si.prev_short - 1
        df["date"] = df.date.astype("datetime64[ns]")
        df = df.sort_values("date")
        df = pd.merge_asof(df, si[["public_date", "ticker", "settlement_date", "short_shares",
                                   "days_to_cover", "si_change"]],
                           left_on="date", right_on="public_date", by="ticker", direction="backward")
        settle_factor = factor_at(factor, df.settlement_date, df.ticker)
        shares_map = uni["shares_out_now"].reindex(df.ticker).to_numpy(dtype="float64")
        df["si_pct_shares_approx"] = df.short_shares * settle_factor / shares_map
        df["si_age_days"] = (df.date - df.settlement_date).dt.days
        df = df.drop(columns=["public_date"])
        df["short_shares_adj"] = df.short_shares * settle_factor

    # Point-in-time shares outstanding from SEC filings (public from the filed date).
    try:
        sh = pd.read_parquet(f"{data_dir}/shares_history.parquet")
    except Exception:
        sh = pd.DataFrame()
    if len(sh):
        sh = sh.copy()
        sh["public_date"] = (sh.filed + pd.Timedelta(days=1)).astype("datetime64[ns]")
        sh["end"] = sh["end"].astype("datetime64[ns]")
        sh = sh.sort_values(["public_date", "end"]).drop_duplicates(["ticker", "public_date"], keep="last")
        df["date"] = df.date.astype("datetime64[ns]")
        df = pd.merge_asof(df.sort_values("date"), sh[["public_date", "ticker", "end", "shares"]]
                           .rename(columns={"end": "shares_end", "shares": "sec_shares"}),
                           left_on="date", right_on="public_date", by="ticker", direction="backward")
        stale = (df.date - df.shares_end).dt.days > 200          # no filing in ~2 quarters: don't trust
        shares_adj = df.sec_shares * factor_at(factor, df.shares_end, df.ticker)
        shares_adj[stale.to_numpy()] = np.nan
        df["shares_adj_pit"] = shares_adj
        df["mcap_m"] = df.close_adj * df.shares_adj_pit / 1e6
        if "short_shares_adj" in df:
            df["si_pct_shares"] = df.short_shares_adj / df.shares_adj_pit
        df = df.drop(columns=["public_date"])

    df["sector"] = uni["sector"].reindex(df.ticker).to_numpy()
    df["industry"] = uni["industry"].reindex(df.ticker).to_numpy()
    df["exchange"] = uni["exchange"].reindex(df.ticker).to_numpy()
    df["young"] = df.listed_bars < 252
    df["winner"] = df.fwd_max_40 >= WIN_PCT
    df["loser"] = df.fwd_min_40 <= LOSE_PCT
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


if __name__ == "__main__":
    data_dir, out = sys.argv[1], sys.argv[2]
    frame = build(data_dir)
    frame.to_parquet(out, compression="zstd")
    print(f"{len(frame):,} rows, {frame.ticker.nunique()} tickers, "
          f"winner rate {frame.winner.mean():.2%}, loser rate {frame.loser.mean():.2%}")
