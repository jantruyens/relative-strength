#!/usr/bin/env python
"""Daily candidate screen from the big-mover study (research/big_movers).

Runs after setups.py, reusing data/price_history.json, output/rs_signals.csv
and output/rs_market_data.csv. One extra download: the latest FINRA short
interest file (one request). Writes output/candidates.csv.

Screen (tested 2026-12-02, Jul 2021 - Oct 2026; vs stocks of the same
volatility: 1.29x the 3-ADR runs up within 10 sessions, 0.97x the runs down):

  Market     SPY above its 200-day SMA (column Regime_OK; every row the same)
  Tradable   price >= CAND_MIN_PRICE, 50-day avg $ volume >= CAND_MIN_DVOL_M
  Interest   a 9M EP in the last 20 sessions: close >= +4% vs prior close,
             volume above the prior day and >= 8.9M shares
  Noise      20-day ADR below CAND_MAX_ADR %
  Quality    Leader (RS >= 90, blue dot in the last 20 sessions, within 15%
             of the 52-week high, above a rising 50-day SMA)
             OR short interest >= CAND_MIN_SHORT_PCT % of shares outstanding
             with RS >= CAND_MIN_RS_SHORT

Entry-zone columns (research/big_movers/pullbacks.py): distance from the close
to the 21-day EMA and the 8-week EMA in ADR units, the zone it falls in, and
whether today was a shakeout (low below the 21-day EMA, close above). In the
study, leaders slightly undercutting the 21-day EMA (0-1 ADR below) made
1.14x the 3-ADR runs up of volatility-matched stocks, leaders just above it
1.02x, and the middle zone (1-3 ADR above) 0.96x. Undercuts also bring more
sharp drops: that is what the stop under the level is for.

Market health (research/big_movers/healthgauge.py): the share of tradable
stocks passing the leader screen, against its median of the previous ~6
months (126 sessions, rebuilt each day from the price history). On days with
SPY above its 200-day the screen worked clearly better with the share above
its median (2022-24 and 2025-26). Columns Leader_Count, Leader_Share_Pct,
Leader_Median_Pct, Leaders_Above_Median (same on every row); the daily series
goes to output/market_health.csv.

Industry rank (research/big_movers/groups.py, races.py): industries scored on
0.2 x 1M + 0.4 x 3M + 0.4 x 6M median return of their LIQUID members (price
and dollar volume as the tradable filter; 5+ such members), ranked 0-100.
Liquid members only, so a giant group full of illiquid micro-caps
(Biotechnology) isn't dragged down by them. Information only: for RS 90+
stocks a bottom-20% industry hurt in both periods, but for candidate-screen
stocks it did not (race test 2026-12-04: +0.27 ADR in a bottom-20% industry
vs +0.24 elsewhere), so it no longer filters. Industry_Rank_Pct,
Bottom20_Industry.

Inside_Day (research/big_movers/tightentry_intraday.py): today's high below
yesterday's and low above yesterday's. On 1-hour bars (2024-2026), a buy-stop
above the inside-day high with the stop under its low, cancelled if the low
broke first, made +0.17R per trade after TOB on candidate stocks, against
+0.08R for buying above yesterday's high (not proven: -0.21R in 2024).

Candidate = SPY above its 200-day. The CSV lists every stock that passes the
stock conditions, so a failed market filter shows as Candidate = False
instead of a missing row. Not a buy
list: the entry is a separate decision.
"""

import io
import json
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
import yaml

from setups import blue_dots, daily_frame

DIR = os.path.dirname(os.path.realpath(__file__))
PRICE_DATA = os.path.join(DIR, "data", "price_history.json")
RS_SIGNALS = os.path.join(DIR, "output", "rs_signals.csv")
MARKET_DATA = os.path.join(DIR, "output", "rs_market_data.csv")
OUTPUT = os.path.join(DIR, "output", "candidates.csv")
HEALTH_OUTPUT = os.path.join(DIR, "output", "market_health.csv")
HEALTH_DAYS = 126            # ~6 months of history for the median
GROUP_EXCLUDE = {"Shell Companies", "n/a", "", None}
FINRA_URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d}.csv"

DEFAULTS = {
    "CAND_MIN_PRICE": 3.0,
    "CAND_MIN_DVOL_M": 3.0,
    "CAND_MAX_ADR": 10.0,
    "CAND_MIN_SHORT_PCT": 10.0,
    "CAND_MIN_RS_SHORT": 50,
    "CAND_LEADER_RS": 90,
    "CAND_LEADER_MAX_FROM_HIGH": 15.0,
    "CAND_EP_VOLUME": 8_900_000,
    "CAND_EP_PCT": 4.0,
}

COLUMNS = [
    "Ticker", "Candidate", "Branch", "Regime", "Regime_OK", "RS_Rating", "Price",
    "ADR20", "AvgDollarVol50_M", "EP9M_20D", "Last_EP_Date", "Dots_20D",
    "Pct_From_52W_High", "Above_Rising_SMA50", "Short_Pct_Shares", "Days_To_Cover",
    "SI_Settlement", "Sector", "Industry", "As_Of",
    "Dist_21EMA_ADR", "Zone_21EMA", "Dist_8wEMA_ADR", "Zone_8wEMA", "Shakeout_21EMA",
    "Industry_Rank_Pct", "Bottom20_Industry",
    "Leader_Count", "Leader_Share_Pct", "Leader_Median_Pct", "Leaders_Above_Median",
    "Inside_Day",
]

ZONES = [(-np.inf, -1, "Deeper undercut"), (-1, 0, "Slight undercut"), (0, 1, "Near, just above"),
         (1, 3, "Middle (1-3 ADR above)"), (3, np.inf, "Extended")]


def zone(dist):
    if dist is None or not np.isfinite(dist):
        return None
    for lo, hi, name in ZONES:
        if lo <= dist < hi:
            return name
    return None


def ema_8_week(close):
    """8-week EMA on weekly (Friday) closes; the current week uses the latest close."""
    weeks = close.index.to_period("W-FRI")
    weekly = close.groupby(weeks).last()
    if len(weekly) < 9:
        return np.nan
    completed = weekly.iloc[:-1].ewm(span=8, adjust=False).mean()
    alpha = 2 / 9
    return float(alpha * close.iloc[-1] + (1 - alpha) * completed.iloc[-1])


def load_settings():
    settings = dict(DEFAULTS)
    try:
        with open(os.path.join(DIR, "config.yaml"), "r") as stream:
            config = yaml.safe_load(stream) or {}
        for key in DEFAULTS:
            if config.get(key) is not None:
                settings[key] = float(config[key])
    except FileNotFoundError:
        pass
    return settings


def market_regime(spy):
    """'Above 50 & 200', 'Above 200, below 50' or 'Below 200' from SPY closes."""
    close = spy["close"].dropna()
    if len(close) < 200:
        return "Unknown", False
    last, sma50, sma200 = close.iloc[-1], close.tail(50).mean(), close.tail(200).mean()
    if last < sma200:
        return "Below 200", False
    return ("Above 50 & 200" if last >= sma50 else "Above 200, below 50"), True


def stock_metrics(frame, benchmark, settings):
    """Price-based screen inputs for one stock, as of its last bar."""
    close, high, low, vol = frame["close"], frame["high"], frame["low"], frame["volume"]
    if close.dropna().empty:
        return None
    last = close.iloc[-1]
    adr = ((high / low - 1) * 100).tail(20).mean()
    dvol = (close * vol).tail(50).mean() / 1e6
    hi52 = high.tail(252).max()
    sma50 = close.rolling(50).mean()
    rising = bool(len(sma50.dropna()) > 10 and last > sma50.iloc[-1] and sma50.iloc[-1] > sma50.iloc[-11])
    ep = (close / close.shift(1) - 1 >= settings["CAND_EP_PCT"] / 100) & (vol > vol.shift(1)) & (vol >= settings["CAND_EP_VOLUME"])
    recent = ep.tail(20)
    dots, _ = blue_dots(frame, benchmark)
    ema21 = close.ewm(span=21, adjust=False, min_periods=21).mean().iloc[-1]
    ema8w = ema_8_week(close)
    adr_frac = adr / 100 if np.isfinite(adr) and adr > 0 else np.nan
    d21 = (last / ema21 - 1) / adr_frac if np.isfinite(ema21) and np.isfinite(adr_frac) else None
    d8w = (last / ema8w - 1) / adr_frac if np.isfinite(ema8w) and np.isfinite(adr_frac) else None
    return {
        "Price": round(float(last), 2),
        "ADR20": round(float(adr), 2) if np.isfinite(adr) else None,
        "AvgDollarVol50_M": round(float(dvol), 2) if np.isfinite(dvol) else None,
        "EP9M_20D": int(recent.sum()),
        "Last_EP_Date": recent[recent].index[-1].date().isoformat() if recent.any() else None,
        "Dots_20D": int(dots.tail(20).sum()),
        "Pct_From_52W_High": round(float((last / hi52 - 1) * 100), 2) if hi52 and np.isfinite(hi52) else None,
        "Above_Rising_SMA50": rising,
        "As_Of": frame.index[-1].date().isoformat(),
        "Dist_21EMA_ADR": round(float(d21), 2) if d21 is not None else None,
        "Zone_21EMA": zone(d21),
        "Dist_8wEMA_ADR": round(float(d8w), 2) if d8w is not None else None,
        "Zone_8wEMA": zone(d8w),
        "Shakeout_21EMA": bool(np.isfinite(ema21) and low.iloc[-1] < ema21 < last),
        "Inside_Day": bool(len(high) > 1 and high.iloc[-1] < high.iloc[-2] and low.iloc[-1] > low.iloc[-2]),
    }


def panel(frames, field):
    """Ticker -> frame dict to one date x ticker table for one field."""
    return pd.DataFrame({t: f[field] for t, f in frames.items() if field in f and len(f)}).sort_index()


def strength_score(close):
    """rs_ranking.strength over the whole table: quarter returns over 63/126/189/252 bars,
    most recent quarter weighted double. Rows with less than a year of data get NaN."""
    q = [close / close.shift(n * 63 - 1) - 1 for n in (1, 2, 3, 4)]
    return 0.4 * q[0] + 0.2 * q[1] + 0.2 * q[2] + 0.2 * q[3]


def market_health(frames, benchmark, settings, days=HEALTH_DAYS):
    """Share of tradable stocks passing the leader screen, per session, for the last
    `days` sessions plus the median that each day is compared with (previous `days`
    sessions, so the first rows have a short or missing median)."""
    close, high, low, vol = (panel(frames, f) for f in ("close", "high", "low", "volume"))
    if close.empty:
        return pd.DataFrame()
    rs = strength_score(close).rank(axis=1, pct=True) * 100
    line = close.div(benchmark["close"].reindex(close.index), axis=0)
    dots = line.eq(line.rolling(250, min_periods=1).max()) & line.notna()
    dots20 = dots.astype(float).rolling(20, min_periods=1).sum()
    hi52 = high.rolling(252, min_periods=1).max()
    sma50 = close.rolling(50).mean()
    dvol = (close * vol).rolling(50).mean() / 1e6
    tradable = (close >= settings["CAND_MIN_PRICE"]) & (dvol >= settings["CAND_MIN_DVOL_M"])
    leader = (tradable & (rs >= settings["CAND_LEADER_RS"]) & (dots20 >= 1)
              & (close / hi52 - 1 >= -settings["CAND_LEADER_MAX_FROM_HIGH"] / 100)
              & (close > sma50) & (sma50 > sma50.shift(10)))
    out = pd.DataFrame({"Tradable": tradable.sum(axis=1), "Leaders": leader.sum(axis=1)})
    out = out[rs.notna().sum(axis=1) > 50]                  # sessions with a full year of history
    out["Leader_Share_Pct"] = out.Leaders / out.Tradable * 100
    out["Median_Prev_6M_Pct"] = out.Leader_Share_Pct.rolling(days, min_periods=20).median().shift(1)
    out["Above_Median"] = out.Leader_Share_Pct > out.Median_Prev_6M_Pct
    out.index.name = "Date"
    return out.tail(days).round(3)


def industry_ranks(frames, industries, settings=None):
    """Industry score 0.2 x 1M + 0.4 x 3M + 0.4 x 6M median return of liquid members (5+),
    as a 0-100 percentile rank. Returns {industry: rank}."""
    settings = settings or DEFAULTS
    rows = []
    for ticker, f in frames.items():
        ind = industries.get(ticker)
        c = f["close"].dropna() if "close" in f else pd.Series(dtype=float)
        if ind in GROUP_EXCLUDE or (isinstance(ind, float) and np.isnan(ind)) or len(c) < 127:
            continue
        dvol = (f["close"] * f["volume"]).tail(50).mean() / 1e6 if "volume" in f else np.nan
        if not (c.iloc[-1] >= settings["CAND_MIN_PRICE"] and dvol >= settings["CAND_MIN_DVOL_M"]):
            continue
        last = c.iloc[-1]
        rows.append((ind, last / c.iloc[-22] - 1, last / c.iloc[-64] - 1, last / c.iloc[-127] - 1))
    if not rows:
        return {}
    d = pd.DataFrame(rows, columns=["ind", "m1", "m3", "m6"])
    g = d.groupby("ind").agg(m1=("m1", "median"), m3=("m3", "median"), m6=("m6", "median"), n=("m1", "size"))
    g = g[g.n >= 5]
    score = 0.2 * g.m1 + 0.4 * g.m3 + 0.4 * g.m6
    return (score.rank(pct=True) * 100).round(1).to_dict()


def latest_finra(today=None, days_back=45):
    """Most recent published FINRA short interest file (settlement mid-month / month end)."""
    today = today or date.today()
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (relative-strength candidates)"
    for back in range(days_back):
        day = today - timedelta(days=back)
        if day.weekday() >= 5:
            continue
        try:
            r = session.get(FINRA_URL.format(d=day.strftime("%Y%m%d")), timeout=30)
        except Exception:
            continue
        if r.status_code != 200 or len(r.text) < 1000:
            continue
        sep = "|" if r.text[:500].count("|") > r.text[:500].count(",") else ","
        raw = pd.read_csv(io.StringIO(r.text), sep=sep, dtype=str)
        cols = {c.lower(): c for c in raw.columns}
        get = lambda name: raw[cols[name.lower()]] if name.lower() in cols else pd.Series(np.nan, index=raw.index)
        si = pd.DataFrame({
            "Ticker": get("symbolCode").str.strip(),
            "short_shares": pd.to_numeric(get("currentShortPositionQuantity"), errors="coerce"),
            "Days_To_Cover": pd.to_numeric(get("daysToCoverQuantity"), errors="coerce"),
        }).dropna(subset=["Ticker"]).drop_duplicates("Ticker", keep="last").set_index("Ticker")
        si["SI_Settlement"] = day.isoformat()
        print(f"candidates: FINRA short interest settlement {day} ({len(si)} symbols)")
        return si
    print("candidates: no FINRA file found; short-interest branch skipped")
    return pd.DataFrame(columns=["short_shares", "Days_To_Cover", "SI_Settlement"])


def screen(price_data, signals, market, short_interest, settings, benchmark_ticker="^GSPC", regime_ticker="SPY"):
    benchmark = daily_frame(price_data.get(benchmark_ticker, {}).get("candles", []))
    regime, regime_ok = market_regime(daily_frame(price_data.get(regime_ticker, {}).get("candles", [])))
    signals = signals.copy()
    signals["Percentile"] = pd.to_numeric(signals["Percentile"], errors="coerce")
    shares = pd.to_numeric(market.set_index("Ticker")["SharesOutstanding"], errors="coerce") if len(market) else pd.Series(dtype=float)
    frames = {}
    for ticker in signals["Ticker"]:
        try:
            frames[ticker] = daily_frame(price_data.get(ticker, {}).get("candles", []))
        except Exception as exc:
            print(f"candidates: {ticker} skipped ({exc})")
    try:
        health = market_health(frames, benchmark, settings)
    except Exception as exc:  # the gauge must not sink the screen
        print(f"candidates: market health skipped ({exc})")
        health = pd.DataFrame()
    last = health.iloc[-1] if len(health) else None
    gauge = {
        "Leader_Count": int(last.Leaders) if last is not None else None,
        "Leader_Share_Pct": round(float(last.Leader_Share_Pct), 2) if last is not None else None,
        "Leader_Median_Pct": round(float(last.Median_Prev_6M_Pct), 2) if last is not None and pd.notna(last.Median_Prev_6M_Pct) else None,
        "Leaders_Above_Median": bool(last.Above_Median) if last is not None and pd.notna(last.Median_Prev_6M_Pct) else None,
    }
    ranks = industry_ranks(frames, dict(zip(signals["Ticker"], signals.get("Industry", pd.Series(index=signals.index)))),
                           settings)
    rows = []
    for info in signals.to_dict("records"):
        ticker = info["Ticker"]
        if ticker not in frames:
            continue
        try:
            m = stock_metrics(frames[ticker], benchmark, settings)
        except Exception as exc:  # one bad series must not sink the screen
            print(f"candidates: {ticker} skipped ({exc})")
            continue
        if not m or m["ADR20"] is None or m["AvgDollarVol50_M"] is None:
            continue
        if not (m["Price"] >= settings["CAND_MIN_PRICE"] and m["AvgDollarVol50_M"] >= settings["CAND_MIN_DVOL_M"]
                and m["EP9M_20D"] >= 1 and m["ADR20"] < settings["CAND_MAX_ADR"]):
            continue
        rs = info.get("Percentile")
        leader = bool(rs is not None and rs >= settings["CAND_LEADER_RS"] and m["Dots_20D"] >= 1
                      and m["Pct_From_52W_High"] is not None
                      and m["Pct_From_52W_High"] >= -settings["CAND_LEADER_MAX_FROM_HIGH"]
                      and m["Above_Rising_SMA50"])
        short_pct = None
        if ticker in short_interest.index and ticker in shares.index and shares.get(ticker, 0) > 0:
            short_pct = round(float(short_interest.at[ticker, "short_shares"] / shares[ticker] * 100), 2)
        short_ok = bool(short_pct is not None and short_pct >= settings["CAND_MIN_SHORT_PCT"]
                        and rs is not None and rs >= settings["CAND_MIN_RS_SHORT"])
        if not (leader or short_ok):
            continue
        ind_rank = ranks.get(info.get("Industry"))
        bottom = bool(ind_rank is not None and ind_rank <= 20)
        rows.append({
            "Ticker": ticker,
            "Branch": "Leader + short" if leader and short_ok else ("Leader" if leader else "Short"),
            "Regime": regime, "Regime_OK": regime_ok, "Candidate": regime_ok,
            "Industry_Rank_Pct": ind_rank, "Bottom20_Industry": bottom, **gauge,
            "RS_Rating": rs, **m, "Short_Pct_Shares": short_pct,
            "Days_To_Cover": short_interest["Days_To_Cover"].get(ticker) if ticker in short_interest.index else None,
            "SI_Settlement": short_interest["SI_Settlement"].get(ticker) if ticker in short_interest.index else None,
            "Sector": info.get("Sector"), "Industry": info.get("Industry"),
        })
    frame = pd.DataFrame(rows, columns=COLUMNS)
    order = {"Leader + short": 0, "Leader": 1, "Short": 2}
    if not frame.empty:
        frame = frame.assign(_b=frame.Branch.map(order)).sort_values(["_b", "RS_Rating"], ascending=[True, False]).drop(columns="_b")
    return frame.reset_index(drop=True), regime, health


def main():
    with open(PRICE_DATA, "r", encoding="utf-8") as fp:
        price_data = json.load(fp)
    signals = pd.read_csv(RS_SIGNALS, keep_default_na=False, na_values=[""])
    try:
        market = pd.read_csv(MARKET_DATA, keep_default_na=False, na_values=[""])
    except FileNotFoundError:
        market = pd.DataFrame(columns=["Ticker", "SharesOutstanding"])
    benchmark, regime_ticker = "^GSPC", "SPY"
    try:
        with open(os.path.join(DIR, "config.yaml"), "r") as stream:
            config = yaml.safe_load(stream) or {}
        benchmark = config.get("RS_LINE_REFERENCE_TICKER", benchmark)
        regime_ticker = config.get("REFERENCE_TICKER", regime_ticker)
    except FileNotFoundError:
        pass
    frame, regime, health = screen(price_data, signals, market, latest_finra(), load_settings(), benchmark, regime_ticker)
    frame.to_csv(OUTPUT, index=False, encoding="utf-8")
    if len(health):
        health.to_csv(HEALTH_OUTPUT, encoding="utf-8")
        h = health.iloc[-1]
        print(f"✓ market_health.csv: {int(h.Leaders)} leaders ({h.Leader_Share_Pct:.1f}% of tradable), "
              f"6-month median {h.Median_Prev_6M_Pct:.1f}% -> {'above' if h.Above_Median else 'below'}")
    print(f"✓ candidates.csv: {len(frame)} stocks pass the stock filters; market: {regime}")
    if len(frame):
        print(",".join(frame["Ticker"].astype(str)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
