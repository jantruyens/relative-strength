"""Freshness and merge rules for data_persist/ticker_info.json.

Pure helpers (no network, no file I/O) so they can be unit-tested and shared
by rs_data.py (writes the cache) and rs_ranking.py (reads it).

Why this exists: the cache used to be filled once per ticker and never
refreshed, so MarketCap / Float / ShortFloatPct froze at the first fetch.
"Float" also held shares outstanding, and ShortFloatPct fell back to
shortRatio (days to cover), mixing two units in one column.

Schema version 2 entries carry "infoFetched" (ISO date of the last successful
.info call). Entries without it are version 1: their floatShares and
shortPercentOfFloat values are not trustworthy and are hidden from output.
"""
from datetime import date

FETCHED_KEY = "infoFetched"

# Fields that were wrong in schema v1 and must not be shown until re-fetched.
V1_UNTRUSTED = ("floatShares", "shortPercentOfFloat")

REQUIRED_KEYS = ("marketCap", "revenueGrowth", "exchange", FETCHED_KEY)


def _missing(value):
    return value is None or value == "n/a"


def info_age_days(info, today=None):
    """Days since the last successful fetch, or None if never fetched (v1)."""
    today = today or date.today()
    try:
        fetched = date.fromisoformat(info[FETCHED_KEY])
    except (KeyError, TypeError, ValueError):
        return None
    return (today - fetched).days


def needs_refresh(info, max_age_days, today=None):
    """True when the entry is absent, lacks fields, is v1, or is too old."""
    if not isinstance(info, dict):
        return True
    if any(key not in info for key in REQUIRED_KEYS):
        return True
    age = info_age_days(info, today)
    return age is None or age >= max_age_days


def merge_info(old, new):
    """Keep old values where a refresh came back empty (Yahoo hiccup or 429).

    A failed .info call must never wipe good sector/industry data. Values from
    a v1 entry are only carried over for fields that were correct in v1.
    """
    old = old if isinstance(old, dict) else {}
    old_is_v1 = FETCHED_KEY not in old
    merged = dict(new)
    for key, old_value in old.items():
        if old_is_v1 and key in V1_UNTRUSTED:
            continue
        if _missing(merged.get(key)) and not _missing(old_value):
            merged[key] = old_value
    return merged


def trusted_value(info, field):
    """Read a field, hiding v1 values that are known to be wrong."""
    if not isinstance(info, dict):
        return None
    if field in V1_UNTRUSTED and FETCHED_KEY not in info:
        return None
    value = info.get(field)
    return None if value == "n/a" else value


def live_market_cap(info, price):
    """Shares outstanding x latest close, so market cap tracks price daily.

    Falls back to the cached marketCap when shares outstanding is unknown.
    """
    shares = trusted_value(info, "sharesOutstanding")
    if shares and price:
        return float(shares) * float(price)
    return trusted_value(info, "marketCap")
