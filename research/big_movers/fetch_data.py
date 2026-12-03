"""Raw data for the big-mover study (run by .github/workflows/big_movers_data.yml).

Writes to research/big_movers/data/ (committed to the research-data branch,
never to main):
  close/high/low/volume.parquet  wide, dates x tickers, float32, split-adjusted
  splits.parquet                 long: date, ticker, ratio (Yahoo split events)
  short_interest.parquet         long: FINRA consolidated short interest
  universe.parquet               ticker, name, exchange, sector, industry, shares_out_now
  shares_history.parquet         SEC dei:EntityCommonStockSharesOutstanding per filing (end, filed)
  manifest.json                  coverage counts, for sanity checks

Point-in-time notes (handled in the feature step, not here):
  - Prices are split-adjusted by Yahoo. Raw price level = adjusted price x the
    product of all split ratios AFTER that date (splits.parquet).
  - FINRA short interest is published ~7 business days after the settlement
    date; the feature step lags it so nothing is used before it was public.
  - FINRA covers exchange-listed stocks only from June 2021.
  - Survivorship: the universe is today's listed stocks. Delisted names are not
    in free Yahoo data, so they are missing from the control group.
"""
import io
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import requests
import yfinance as yf

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
START = "2020-05-01"           # 12+ months of history before the first FINRA print
BENCHMARKS = ["SPY", "^GSPC", "QQQ", "ONEQ", "^IXIC", "IWM", "RSP"]
BATCH = 200
FINRA_URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d}.csv"
FINRA_FIRST_MONTH = date(2021, 5, 1)
NAME_EXCLUDE = re.compile(r"\b(Warrants?|Units?|Rights?)\b", re.I)
TICKER_INFO = os.path.join(os.path.dirname(OUT), "..", "..", "data_persist", "ticker_info.json")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Universe ────────────────────────────────────────────────────────────────

def load_universe():
    urls = ["https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt",
            "https://ftp.nasdaqtrader.com/SymbolDirectory/nasdaqtraded.txt"]
    text = None
    for url in urls:
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            text = r.text
            break
        except Exception as e:
            log(f"universe download failed from {url}: {e}")
    if text is None:
        sys.exit("No universe file")
    rows = []
    for line in text.splitlines()[1:]:
        v = line.split("|")
        if len(v) < 8:
            continue
        ticker, name, exch, etf, test = v[1].strip(), v[2].strip(), v[3].strip(), v[5].strip(), v[7].strip()
        if re.fullmatch(r"[A-Z]+", ticker) and etf == "N" and test == "N" and not NAME_EXCLUDE.search(name):
            rows.append({"ticker": ticker, "name": name, "exchange": exch})
    uni = pd.DataFrame(rows).drop_duplicates("ticker")
    try:
        info = json.load(open(TICKER_INFO, encoding="utf-8"))
        uni["sector"] = uni.ticker.map(lambda t: (info.get(t) or {}).get("info", {}).get("sector"))
        uni["industry"] = uni.ticker.map(lambda t: (info.get(t) or {}).get("info", {}).get("industry"))
    except Exception as e:
        log(f"ticker_info.json not usable: {e}")
    log(f"universe: {len(uni)} common stocks")
    return uni


# ── Prices ──────────────────────────────────────────────────────────────────

def download_batch(tickers, attempt=1):
    try:
        df = yf.download(tickers, start=START, interval="1d", auto_adjust=False, actions=True,
                         group_by="column", threads=True, progress=False, timeout=60)
    except Exception as e:
        log(f"batch failed (attempt {attempt}): {e}")
        if attempt < 3:
            time.sleep(10 * attempt)
            return download_batch(tickers, attempt + 1)
        return None
    if df is None or df.empty:
        return None
    if not isinstance(df.columns, pd.MultiIndex):        # single ticker
        df.columns = pd.MultiIndex.from_product([df.columns, tickers])
    return df


def download_prices(tickers):
    fields = {"Close": [], "High": [], "Low": [], "Volume": [], "Stock Splits": []}
    for i in range(0, len(tickers), BATCH):
        batch = tickers[i:i + BATCH]
        df = download_batch(batch)
        if df is not None:
            for f in fields:
                if f in df.columns.get_level_values(0):
                    fields[f].append(df[f])
        if (i // BATCH) % 5 == 0:
            log(f"prices: {min(i + BATCH, len(tickers))}/{len(tickers)}")
    out = {f: pd.concat(parts, axis=1) if parts else pd.DataFrame() for f, parts in fields.items()}
    for f in out:
        out[f] = out[f].loc[:, ~out[f].columns.duplicated()].sort_index()
    return out


# ── FINRA short interest ────────────────────────────────────────────────────

def finra_candidates(today):
    """Settlement dates fall mid-month and at month end: try days 9-17 and 24-31."""
    d = FINRA_FIRST_MONTH
    while d <= today:
        for day in list(range(9, 18)) + list(range(24, 32)):
            try:
                cand = d.replace(day=day)
            except ValueError:
                continue
            if cand.weekday() < 5 and cand <= today:
                yield cand
        d = (d.replace(day=28) + timedelta(days=4)).replace(day=1)


def fetch_finra(day, session):
    url = FINRA_URL.format(d=day.strftime("%Y%m%d"))
    for attempt in range(3):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 404 or r.status_code == 403:
                return None
            r.raise_for_status()
            text = r.text
            sep = "|" if text[:500].count("|") > text[:500].count(",") else ","
            return pd.read_csv(io.StringIO(text), sep=sep, dtype=str)
        except Exception as e:
            if attempt == 2:
                log(f"FINRA {day} failed: {e}")
            time.sleep(3 * (attempt + 1))
    return None


def download_short_interest(symbols):
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (research; relative-strength repo)"
    days = list(finra_candidates(date.today()))
    log(f"FINRA: probing {len(days)} candidate dates")
    with ThreadPoolExecutor(max_workers=6) as pool:
        frames = [f for f in pool.map(lambda d: fetch_finra(d, session), days) if f is not None]
    if not frames:
        log("FINRA: no files found")
        return pd.DataFrame()
    log(f"FINRA: {len(frames)} files; columns of first: {list(frames[0].columns)}")
    si = pd.concat(frames, ignore_index=True)
    cols = {c.lower(): c for c in si.columns}

    def col(*names):
        for n in names:
            if n.lower() in cols:
                return si[cols[n.lower()]]
        return pd.Series(pd.NA, index=si.index)

    tidy = pd.DataFrame({
        "ticker": col("symbolCode", "symbol").str.strip(),
        "settlement_date": pd.to_datetime(col("settlementDate", "settlement_date"), errors="coerce"),
        "short_shares": pd.to_numeric(col("currentShortPositionQuantity", "currentShortQuantity"), errors="coerce"),
        "avg_daily_volume": pd.to_numeric(col("averageDailyVolumeQuantity"), errors="coerce"),
        "days_to_cover": pd.to_numeric(col("daysToCoverQuantity"), errors="coerce"),
        "market_class": col("marketClassCode").str.strip(),
    })
    tidy = tidy[tidy.ticker.isin(set(symbols))].dropna(subset=["settlement_date"])
    tidy = tidy.drop_duplicates(["ticker", "settlement_date"], keep="last")
    log(f"FINRA: {len(tidy)} rows, {tidy.settlement_date.nunique()} settlement dates, "
        f"{tidy.settlement_date.min()} .. {tidy.settlement_date.max()}")
    return tidy


# ── Current shares outstanding (for approximate historical market cap) ─────

def shares_now(ticker):
    for wait in (0, 2):
        time.sleep(wait)
        try:
            value = float(yf.Ticker(ticker).fast_info["shares"])
            if value > 0:
                return value
        except Exception:
            pass
    return None


def fetch_shares(tickers):
    """Current shares (fallback only). One quick pass; Yahoo rate-limits hard."""
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(shares_now, tickers))
    log(f"shares now (Yahoo): {sum(v is not None for v in result)}/{len(tickers)}")
    return result


# ── SEC: historical shares outstanding (point in time, with filed date) ────

SEC_UA = {"User-Agent": "relative-strength research jantruyens@users.noreply.github.com",
          "Accept-Encoding": "gzip, deflate"}
SEC_CONCEPT = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/dei/EntityCommonStockSharesOutstanding.json"


def sec_concept(item, session):
    ticker, cik = item
    for attempt in range(4):
        time.sleep(0.45)                       # 4 workers x ~2/s stays under SEC's 10 req/s
        try:
            r = session.get(SEC_CONCEPT.format(cik=cik), timeout=30)
            if r.status_code == 404:
                return []
            if r.status_code in (403, 429, 503):
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            rows = []
            for unit_rows in r.json().get("units", {}).values():
                for u in unit_rows:
                    rows.append({"ticker": ticker, "cik": cik, "end": u.get("end"), "filed": u.get("filed"),
                                 "shares": u.get("val"), "form": u.get("form")})
            return rows
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def sec_shares_history(tickers):
    session = requests.Session()
    session.headers.update(SEC_UA)
    try:
        mapping = session.get("https://www.sec.gov/files/company_tickers.json", timeout=60).json()
    except Exception as e:
        log(f"SEC ticker map failed: {e}")
        return pd.DataFrame()
    cik_of = {v["ticker"].upper(): int(v["cik_str"]) for v in mapping.values()}
    items = [(t, cik_of[t]) for t in tickers if t in cik_of]
    log(f"SEC: {len(items)}/{len(tickers)} tickers have a CIK")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda it: sec_concept(it, session), items))
    failed = sum(r is None for r in results)
    rows = [row for r in results if r for row in r]
    hist = pd.DataFrame(rows)
    if hist.empty:
        log(f"SEC: no share history (failed requests: {failed})")
        return hist
    hist["end"] = pd.to_datetime(hist["end"], errors="coerce")
    hist["filed"] = pd.to_datetime(hist["filed"], errors="coerce")
    hist["shares"] = pd.to_numeric(hist["shares"], errors="coerce")
    hist = hist.dropna(subset=["end", "filed", "shares"])
    hist = hist[hist.shares > 0]
    # Multi-class issuers report one value per class on the same filing: sum them.
    hist = hist.groupby(["ticker", "cik", "end", "filed", "form"], as_index=False).shares.sum()
    log(f"SEC: {len(hist)} share records for {hist.ticker.nunique()} tickers "
        f"({failed} failed requests), {hist.end.min().date()} .. {hist.end.max().date()}")
    return hist


def main():
    os.makedirs(OUT, exist_ok=True)
    uni = load_universe()
    tickers = uni.ticker.tolist()

    prices = download_prices(tickers + BENCHMARKS)
    missing = [t for t in tickers if t not in prices["Close"].columns or prices["Close"][t].notna().sum() == 0]
    log(f"prices: {len(tickers) - len(missing)} with data, {len(missing)} missing; retrying missing once")
    if missing:
        retry = download_prices(missing)
        for f in prices:
            if not retry[f].empty:
                keep = [c for c in retry[f].columns if retry[f][c].notna().any()]
                prices[f] = pd.concat([prices[f].drop(columns=keep, errors="ignore"), retry[f][keep]], axis=1)

    for f, name in [("Close", "close"), ("High", "high"), ("Low", "low"), ("Volume", "volume")]:
        frame = prices[f].dropna(axis=1, how="all").astype("float32")
        frame.index = pd.to_datetime(frame.index).tz_localize(None)
        frame.to_parquet(os.path.join(OUT, f"{name}.parquet"), compression="zstd")
        log(f"saved {name}: {frame.shape}")
    splits = prices["Stock Splits"]
    splits.index = pd.to_datetime(splits.index).tz_localize(None)
    splits = splits.stack()
    splits = splits[splits > 0].rename("ratio").reset_index()
    splits.columns = ["date", "ticker", "ratio"]
    splits.to_parquet(os.path.join(OUT, "splits.parquet"))
    log(f"saved splits: {len(splits)} events")

    si = download_short_interest(tickers)
    if not si.empty:
        si.to_parquet(os.path.join(OUT, "short_interest.parquet"), compression="zstd")

    sec = sec_shares_history(tickers)
    if not sec.empty:
        sec.to_parquet(os.path.join(OUT, "shares_history.parquet"))
    log("shares outstanding (current) via fast_info, fallback only")
    uni["shares_out_now"] = fetch_shares(tickers)
    uni.to_parquet(os.path.join(OUT, "universe.parquet"))

    close = pd.read_parquet(os.path.join(OUT, "close.parquet"))
    manifest = {
        "built": date.today().isoformat(),
        "universe": len(uni),
        "tickers_with_prices": int(close.shape[1]),
        "first_date": str(close.index.min().date()),
        "last_date": str(close.index.max().date()),
        "split_events": int(len(splits)),
        "finra_rows": int(len(si)),
        "finra_dates": int(si.settlement_date.nunique()) if not si.empty else 0,
        "shares_out_known": int(uni.shares_out_now.notna().sum()),
        "sec_share_records": int(len(sec)),
        "sec_tickers": int(sec.ticker.nunique()) if not sec.empty else 0,
    }
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    log(json.dumps(manifest))


if __name__ == "__main__":
    main()
