from pathlib import Path
import importlib.util
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('candidates_under_test', ROOT / 'candidates.py')
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)

SETTINGS = dict(cand.DEFAULTS)


def candles(closes, volumes, start='2025-01-01', spread=0.03):
    dates = pd.bdate_range(start, periods=len(closes))
    return [{'datetime': d.strftime('%Y-%m-%d'), 'open': c, 'high': c * (1 + spread / 2),
             'low': c * (1 - spread / 2), 'close': c, 'volume': v}
            for d, c, v in zip(dates, closes, volumes)]


def trending(n=320, ep_at=-5):
    closes = list(np.linspace(20, 40, n))
    vols = [2_000_000] * n
    closes[ep_at] = closes[ep_at - 1] * 1.06          # +6% day
    for i in range(n + ep_at + 1, n):
        closes[i] = closes[ep_at] * 1.002 ** (i - (n + ep_at))
    vols[ep_at] = 12_000_000                           # > 8.9M and > prior day
    return candles(closes, vols)


def flat(n=320, price=100.0):
    return candles([price] * n, [1_000_000] * n, spread=0.01)


def price_data(stock, spy_closes):
    return {'AAA': {'candles': stock}, '^GSPC': {'candles': flat(len(stock))},
            'SPY': {'candles': candles(spy_closes, [1] * len(spy_closes), spread=0.01)}}


class Regime(unittest.TestCase):
    def test_states(self):
        up = cand.daily_frame(candles(list(np.linspace(100, 200, 260)), [1] * 260))
        self.assertEqual(cand.market_regime(up), ('Above 50 & 200', True))
        dip = list(np.linspace(100, 200, 250)) + [185] * 10
        self.assertEqual(cand.market_regime(cand.daily_frame(candles(dip, [1] * 260)))[0], 'Above 200, below 50')
        down = cand.daily_frame(candles(list(np.linspace(200, 100, 260)), [1] * 260))
        self.assertEqual(cand.market_regime(down), ('Below 200', False))


class Screen(unittest.TestCase):
    def signals(self, rs):
        return pd.DataFrame([{'Ticker': 'AAA', 'Percentile': rs, 'Sector': 'Tech', 'Industry': 'Software'}])

    def market(self):
        return pd.DataFrame([{'Ticker': 'AAA', 'SharesOutstanding': 10_000_000}])

    def run_screen(self, rs, short_shares=None, spy=None):
        spy = spy or list(np.linspace(100, 200, 320))
        si = pd.DataFrame({'short_shares': [short_shares], 'Days_To_Cover': [3.0], 'SI_Settlement': ['2026-11-13']},
                          index=['AAA']) if short_shares else pd.DataFrame(columns=['short_shares', 'Days_To_Cover', 'SI_Settlement'])
        return cand.screen(price_data(trending(), spy), self.signals(rs), self.market(), si, SETTINGS)

    def test_leader_with_ep_is_candidate(self):
        frame, regime, _ = self.run_screen(rs=95)
        self.assertEqual(list(frame.Ticker), ['AAA'])
        self.assertEqual(frame.Branch[0], 'Leader')
        self.assertTrue(frame.Candidate[0])
        self.assertEqual(frame.EP9M_20D[0], 1)

    def test_short_branch_needs_rs_50(self):
        frame, _, _ = self.run_screen(rs=60, short_shares=2_000_000)       # 20% of shares
        self.assertEqual(frame.Branch[0], 'Short')
        self.assertAlmostEqual(frame.Short_Pct_Shares[0], 20.0)
        frame, _, _ = self.run_screen(rs=40, short_shares=2_000_000)
        self.assertTrue(frame.empty)

    def test_no_quality_no_row(self):
        frame, _, _ = self.run_screen(rs=70)
        self.assertTrue(frame.empty)

    def test_bad_market_keeps_rows_but_not_candidates(self):
        frame, regime, _ = self.run_screen(rs=95, spy=list(np.linspace(200, 100, 320)))
        self.assertEqual(regime, 'Below 200')
        self.assertFalse(frame.Candidate[0])
        self.assertFalse(frame.Regime_OK[0])


class EntryZone(unittest.TestCase):
    def test_zones(self):
        self.assertEqual(cand.zone(-1.5), 'Deeper undercut')
        self.assertEqual(cand.zone(-0.4), 'Slight undercut')
        self.assertEqual(cand.zone(0.5), 'Near, just above')
        self.assertEqual(cand.zone(2.0), 'Middle (1-3 ADR above)')
        self.assertEqual(cand.zone(4.0), 'Extended')
        self.assertIsNone(cand.zone(None))

    def test_ema_columns_present(self):
        frame = cand.daily_frame(trending())
        bench = cand.daily_frame(flat())
        m = cand.stock_metrics(frame, bench, SETTINGS)
        for col in ('Dist_21EMA_ADR', 'Zone_21EMA', 'Dist_8wEMA_ADR', 'Zone_8wEMA', 'Shakeout_21EMA'):
            self.assertIn(col, m)
        self.assertGreater(m['Dist_21EMA_ADR'], 0)          # rising stock sits above its EMA
        self.assertIsInstance(m['Shakeout_21EMA'], bool)

    def test_8_week_ema_uses_latest_close(self):
        close = pd.Series([10.0] * 60 + [20.0], index=pd.bdate_range('2025-01-01', periods=61))
        self.assertAlmostEqual(cand.ema_8_week(close), 2 / 9 * 20 + 7 / 9 * 10, places=6)


if __name__ == '__main__':
    unittest.main()


class HealthAndGroups(unittest.TestCase):
    def make(self, n_strong, n_weak, n=400):
        """n_strong rising stocks (leaders), n_weak flat stocks, plus the benchmark."""
        frames = {}
        for i in range(n_strong):
            frames[f'S{i}'] = cand.daily_frame(candles(list(np.linspace(20, 60 + i, n)), [1_000_000] * n))
        for i in range(n_weak):
            frames[f'W{i}'] = cand.daily_frame(candles([30.0 + i * 0.01] * n, [1_000_000] * n))
        return frames, cand.daily_frame(flat(n))

    def test_leader_share(self):
        frames, bench = self.make(10, 90)
        h = cand.market_health(frames, bench, SETTINGS)
        self.assertFalse(h.empty)
        last = h.iloc[-1]
        self.assertEqual(int(last.Tradable), 100)
        self.assertEqual(int(last.Leaders), 10)              # the rising stocks are the top 10% by RS
        self.assertAlmostEqual(last.Leader_Share_Pct, 10.0)
        self.assertLessEqual(len(h), cand.HEALTH_DAYS)

    def test_industry_ranks_and_bottom_flag(self):
        frames, _ = self.make(5, 5)
        industries = {**{f'S{i}': 'Up' for i in range(5)}, **{f'W{i}': 'Flat' for i in range(5)}}
        ranks = cand.industry_ranks(frames, industries)
        self.assertGreater(ranks['Up'], ranks['Flat'])
        industries['S0'] = 'Tiny'                             # fewer than 5 members: not ranked
        self.assertNotIn('Tiny', cand.industry_ranks(frames, industries))


class InsideDay(unittest.TestCase):
    def test_flag(self):
        bars = trending()
        bars[-1] = dict(bars[-1], high=bars[-2]['high'] * 0.999, low=bars[-2]['low'] * 1.001)
        m = cand.stock_metrics(cand.daily_frame(bars), cand.daily_frame(flat()), SETTINGS)
        self.assertTrue(m['Inside_Day'])
        m = cand.stock_metrics(cand.daily_frame(trending()), cand.daily_frame(flat()), SETTINGS)
        self.assertFalse(m['Inside_Day'])                    # rising stock: higher highs


class LiquidRank(unittest.TestCase):
    def test_illiquid_members_ignored(self):
        n = 400
        frames = {f'L{i}': cand.daily_frame(candles(list(np.linspace(20, 40, n)), [1_000_000] * n)) for i in range(5)}
        # five illiquid micro-caps crashing in the same industry: must not drag the rank down
        frames.update({f'M{i}': cand.daily_frame(candles(list(np.linspace(2, 0.5, n)), [1_000] * n)) for i in range(5)})
        frames.update({f'O{i}': cand.daily_frame(candles([30.0] * n, [1_000_000] * n)) for i in range(5)})
        ind = {**{f'L{i}': 'Bio' for i in range(5)}, **{f'M{i}': 'Bio' for i in range(5)},
               **{f'O{i}': 'Flat' for i in range(5)}}
        ranks = cand.industry_ranks(frames, ind, SETTINGS)
        self.assertGreater(ranks['Bio'], ranks['Flat'])
