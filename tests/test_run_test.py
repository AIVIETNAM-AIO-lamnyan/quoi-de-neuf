import unittest

import numpy as np
import pandas as pd

from src.pipeline.run_test import summarize_test


class TestEvaluation(unittest.TestCase):
    def test_mean_of_each_normalized_score_per_pair(self):
        rows = []
        for model in ("gmm", "agglomerative"):
            for embedding in ("tfidf_svd", "phow2v", "bi_encoder"):
                for fold in (1, 2, 3):
                    rows.append({"model": model, "embedding": embedding, "fold": fold,
                                 "S1_sil": fold / 10, "S2_db": 0.3, "S3_ch": 0.4,
                                 "S4_td": 0.5, "S5_tc": 0.6, "S0": 0.0})
        summary = summarize_test(pd.DataFrame(rows))
        self.assertEqual(summary.shape, (6, 7))
        self.assertEqual(summary.columns.tolist(), [
            "model_name", "embed_name", "s1_mean", "s2_mean", "s3_mean", "s4_mean", "s5_mean",
        ])
        np.testing.assert_allclose(summary.iloc[:, 2:], np.tile([0.2, 0.3, 0.4, 0.5, 0.6], (6, 1)))
