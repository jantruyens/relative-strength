from datetime import date
from pathlib import Path
import importlib.util
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('info_cache_under_test', ROOT / 'info_cache.py')
ic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ic)

TODAY = date(2026, 12, 1)
FRESH = {"marketCap": 1e9, "revenueGrowth": 0.1, "exchange": "NASDAQ",
         "infoFetched": "2026-11-28", "floatShares": 5e6,
         "shortPercentOfFloat": 0.25, "sharesOutstanding": 2e7}
V1 = {"marketCap": 1e9, "revenueGrowth": 0.1, "exchange": "NASDAQ",
      "floatShares": 2e7, "shortPercentOfFloat": 3.2, "sector": "Technology"}


class NeedsRefresh(unittest.TestCase):
    def test_fresh_entry_is_kept(self):
        self.assertFalse(ic.needs_refresh(FRESH, 7, TODAY))

    def test_old_entry_is_refreshed(self):
        self.assertTrue(ic.needs_refresh({**FRESH, "infoFetched": "2026-11-20"}, 7, TODAY))

    def test_v1_entry_is_refreshed(self):
        self.assertTrue(ic.needs_refresh(V1, 7, TODAY))

    def test_garbage_is_refreshed(self):
        self.assertTrue(ic.needs_refresh(None, 7, TODAY))
        self.assertTrue(ic.needs_refresh({**FRESH, "infoFetched": "nope"}, 7, TODAY))


class Merge(unittest.TestCase):
    def test_failed_fetch_keeps_good_values(self):
        new = {"sector": "n/a", "floatShares": None, "marketCap": 2e9}
        merged = ic.merge_info({**FRESH, "sector": "Technology"}, new)
        self.assertEqual(merged["sector"], "Technology")
        self.assertEqual(merged["floatShares"], 5e6)
        self.assertEqual(merged["marketCap"], 2e9)

    def test_v1_float_and_short_are_never_carried_over(self):
        merged = ic.merge_info(V1, {"floatShares": None, "shortPercentOfFloat": None,
                                    "sector": "n/a"})
        self.assertIsNone(merged["floatShares"])
        self.assertIsNone(merged["shortPercentOfFloat"])
        self.assertEqual(merged["sector"], "Technology")


class Output(unittest.TestCase):
    def test_v1_float_and_short_are_hidden(self):
        self.assertIsNone(ic.trusted_value(V1, "floatShares"))
        self.assertIsNone(ic.trusted_value(V1, "shortPercentOfFloat"))
        self.assertEqual(ic.trusted_value(V1, "marketCap"), 1e9)

    def test_market_cap_follows_price(self):
        self.assertEqual(ic.live_market_cap(FRESH, 10.0), 2e8)

    def test_market_cap_falls_back_to_cache(self):
        self.assertEqual(ic.live_market_cap(V1, 10.0), 1e9)


if __name__ == '__main__':
    unittest.main()
