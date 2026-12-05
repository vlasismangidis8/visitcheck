"""Tests for visitcheck. Run with:  python -m unittest discover tests"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from visitcheck import (apply_floor, brackets, check, from_npn,  # noqa: E402
                        from_stage_labels, midpoint)
from visitcheck.cli import main  # noqa: E402


def simulated(regime, n=4000, seed=0):
    """Records with a known onset, visited on a fixed schedule or when due."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    truth = 100 + 20 * x + rng.normal(0, 3, n)
    gap = rng.uniform(4, 30, n)
    if regime == 'calendar':
        late = rng.uniform(0, gap)
    else:
        late = np.minimum(rng.exponential(2.0, n), 0.999 * gap)
    hi = truth + late
    # a model that learned the inputs and the average lateness of its labels
    pred = 100 + 20 * x + late.mean()
    return pd.DataFrame(dict(lo=hi - gap, hi=hi, pred=pred,
                             unit=rng.integers(0, 400, n)))


class TestBrackets(unittest.TestCase):

    def test_three_kinds(self):
        v = pd.DataFrame(dict(
            plant=['A', 'A', 'B', 'C', 'C'], year=2020, stage='leaf',
            doy=[10, 20, 15, 5, 25], seen=[0, 1, 1, 0, 0]))
        b = brackets(v, 'plant', 'year', 'stage', 'doy', 'seen').set_index('plant')
        self.assertEqual((b.loc['A', 'lo'], b.loc['A', 'hi'], b.loc['A', 'censor']),
                         (10.0, 20.0, 'interval'))
        self.assertEqual(b.loc['A', 'gap'], 10.0)
        self.assertEqual(b.loc['B', 'censor'], 'left')
        self.assertTrue(np.isinf(b.loc['B', 'lo']))
        self.assertEqual((b.loc['C', 'lo'], b.loc['C', 'censor']), (25.0, 'right'))

    def test_npn_table(self):
        # the columns of a USA-NPN status and intensity file, in its own case
        raw = pd.DataFrame(dict(
            Observation_ID=range(7), Site_ID=[9, 9, 9, 9, 9, 4, 4],
            Individual_ID=[1, 1, 1, 1, 1, 2, 2],
            Phenophase_Description=['Leaves'] * 5 + ['Open flowers'] * 2,
            Observation_Date=['2021-04-01', '2021-04-08', '2021-04-11',
                              '2021-04-15', '2021-04-22', '2022-05-01', '2022-05-09'],
            Day_of_Year=[91, 98, 101, 105, 112, 121, 129],
            Phenophase_Status=[0, 0, -1, 1, 1, 1, 0]))
        v = from_npn(raw)
        self.assertEqual(len(v), 6)                       # the uncertain report is left out
        self.assertEqual(list(v.columns), ['plant', 'site', 'year', 'stage', 'doy', 'seen'])
        b = brackets(v, 'plant', 'year', 'stage', 'doy', 'seen').set_index('plant')
        self.assertEqual((b.loc[1, 'lo'], b.loc[1, 'hi'], b.loc[1, 'censor']),
                         (98.0, 105.0, 'interval'))
        self.assertEqual(b.loc[1, 'year'], 2021)
        self.assertEqual(b.loc[2, 'censor'], 'left')
        # the data service gives the same columns in lower case, and a file
        # may lack the day of year
        low = raw.rename(columns=str.lower).drop(columns='day_of_year')
        pd.testing.assert_frame_equal(from_npn(low), v, check_dtype=False)
        with self.assertRaises(KeyError):
            from_npn(raw.drop(columns='Phenophase_Status'))

    def test_npn_from_the_command_line(self):
        raw = pd.DataFrame(dict(
            Site_ID=7, Individual_ID=[1, 1, 1], Phenophase_Description='Leaves',
            Observation_Date=['2021-04-01', '2021-04-08', '2021-04-15'],
            Day_of_Year=[91, 98, 105], Phenophase_Status=[0, 0, 1]))
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, 'npn.csv'), os.path.join(d, 'b.csv')
            raw.to_csv(src, index=False)
            self.assertEqual(main(['brackets', src, '--npn', '-o', out]), 0)
            b = pd.read_csv(out)
            self.assertEqual((b.lo[0], b.hi[0], b.site[0]), (98.0, 105.0, 7))
            with self.assertRaises(SystemExit):
                main(['brackets', src, '-o', out])

    def test_stage_labels(self):
        v = pd.DataFrame(dict(field='F', season=2020, dos=[10, 30],
                              stage_seen=['emergence', 'tillering']))
        e = from_stage_labels(v, 'field', 'season', 'dos', 'stage_seen',
                              ['emergence', 'tillering', 'jointing'])
        seen = e.groupby('stage').seen.apply(list).to_dict()
        self.assertEqual(seen['emergence'], [True, True])
        self.assertEqual(seen['tillering'], [False, True])
        self.assertEqual(seen['jointing'], [False, False])

    def test_floor_and_midpoint(self):
        lo, hi = np.array([-np.inf, 40.0, -np.inf]), np.array([50.0, 60.0, 30.0])
        f = apply_floor(lo, hi, 35.0)
        self.assertEqual(list(f), [35.0, 40.0, 29.0])   # kept below hi
        self.assertEqual(list(midpoint(f, hi)), [42.5, 50.0, 29.5])


class TestCheck(unittest.TestCase):

    def test_calendar_visits_read_late(self):
        r = check(simulated('calendar'), 'pred', groups='unit').iloc[0]
        self.assertAlmostEqual(r.slope, -0.5, delta=0.05)
        self.assertIn('late', r.reading)

    def test_timed_visits_read_flat(self):
        r = check(simulated('timed'), 'pred', groups='unit').iloc[0]
        self.assertAlmostEqual(r.slope, 0.0, delta=0.05)
        self.assertIn('no lateness', r.reading)

    def test_rising_line_is_flagged(self):
        t = simulated('timed')
        t['pred'] = t.pred + 0.3 * (t.hi - t.lo)       # error grows with the gap
        r = check(t, 'pred').iloc[0]
        self.assertIn('rising', r.reading)

    def test_wide_gaps_can_be_left_out(self):
        t = simulated('calendar')
        wide = t.sample(600, random_state=0).index
        # gaps of another kind: very wide, and their dates not late at all
        t.loc[wide, 'lo'] = t.loc[wide, 'hi'] - 150
        t.loc[wide, 'hi'] = t.loc[wide, 'hi'] - 8
        t.loc[wide, 'lo'] = t.loc[wide, 'hi'] - 150
        pooled = check(t, 'pred', n_boot=200).iloc[0]
        ordinary = check(t, 'pred', n_boot=200, max_gap=30).iloc[0]
        self.assertGreater(pooled.slope, -0.2)
        self.assertAlmostEqual(ordinary.slope, -0.5, delta=0.07)

    def test_by_group(self):
        t = pd.concat([simulated('calendar').assign(stage='a'),
                       simulated('timed', seed=1).assign(stage='b')])
        res = check(t, 'pred', by='stage', n_boot=200).set_index('stage')
        self.assertLess(res.loc['a', 'slope'], -0.4)
        self.assertGreater(res.loc['b', 'slope'], -0.1)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 't.csv')
            simulated('calendar').to_csv(f, index=False)
            self.assertEqual(main(['check', f, '--pred', 'pred']), 0)


class TestQuickModel(unittest.TestCase):

    def test_quick_model_from_the_command_line(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest('scikit-learn not installed')
        t = simulated('calendar', n=3000)
        rng = np.random.default_rng(5)
        t['x'] = (t.pred - t.pred.min()) / 20 + rng.normal(0, 0.01, len(t))
        t['year'] = rng.integers(2018, 2023, len(t))
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 't.csv')
            t.drop(columns='pred').to_csv(f, index=False)
            self.assertEqual(main(['check', f, '--features', 'x',
                                   '--season', 'year']), 0)


class TestObjective(unittest.TestCase):

    def test_gradient_matches_the_likelihood(self):
        try:
            from scipy.stats import norm
            from visitcheck.fit import interval_objective
        except ImportError:
            self.skipTest('scipy not installed')
        lo = np.array([90.0, -np.inf, 95.0])
        hi = np.array([110.0, 105.0, np.inf])
        mu, s, h = np.array([100.0, 101.0, 99.0]), 8.0, 1e-4

        def loss(m):
            a = np.where(np.isfinite(lo), (lo - m) / s, -np.inf)
            b = np.where(np.isfinite(hi), (hi - m) / s, np.inf)
            return -np.log(norm.cdf(b) - norm.cdf(a))
        g, _ = interval_objective(lo, hi, s)(mu, None)
        numeric = (loss(mu + h) - loss(mu - h)) / (2 * h)
        np.testing.assert_allclose(g / s ** 2, numeric, rtol=1e-4)


if __name__ == '__main__':
    unittest.main()
