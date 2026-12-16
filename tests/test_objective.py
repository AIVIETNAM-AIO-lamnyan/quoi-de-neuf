import math
import unittest

from src.pipeline.hyperparam_tuning.objective import combine_scores


class ObjectiveTest(unittest.TestCase):
    # The two arithmetic group means are 0.25 and 0.81.
    scores = {"S1_sil": 0.0, "S2_db": 0.25, "S3_ch": 0.5, "S4_td": 0.72, "S5_tc": 0.9}

    def test_geometric_mean_between_groups_only(self):
        result = combine_scores(self.scores, 0.5, 0.5, "geometric")
        self.assertAlmostEqual(result["cluster_score"], 0.25)
        self.assertAlmostEqual(result["topic_score"], 0.81)
        self.assertAlmostEqual(result["S0"], 0.45)

    def test_zero_group(self):
        scores = dict(self.scores, S4_td=0.0, S5_tc=0.0)
        self.assertEqual(combine_scores(scores, 0.5, 0.5, "geometric")["S0"], 0.0)

    def test_weighted_geometric_and_legacy_arithmetic(self):
        gm = combine_scores(self.scores, 0.75, 0.25, "geometric")
        self.assertAlmostEqual(gm["S0"], math.pow(0.25**3 * 0.81, 0.25))
        am = combine_scores(self.scores, 0.5, 0.5, "arithmetic")
        self.assertAlmostEqual(am["S0"], 0.53)

    def test_invalid_settings(self):
        for args in [(0.1, 0.2, "geometric"), (-0.1, 1.1, "geometric"), (0.5, 0.5, "unknown")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                combine_scores(self.scores, *args)
