import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import load_config
from src.data.data_loader import FoldData
from src.hyperparam_tuning.other_tuning import summarize_test, tune
from src.models import load_frozen


class OtherTuningTest(unittest.TestCase):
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

    def test_train_val_only_and_reload(self):
        config = load_config()
        config["hyperparams"]["gmm"].update(n_components=[3, 3], covariance_type=["diag"])
        config["hyperparams"]["agglomerative"].update(n_clusters=[3, 3], linkage=["ward"])
        X = np.tile(np.eye(3), (4, 1))
        texts = ["football stadium", "chocolate pudding", "guitar concert"] * 4
        data = FoldData(1, "demo", {}, {"val": texts}, {"train": X, "val": X}, {"dim": 3})
        with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
            config["tuning"].update(folds=[1], embeddings=["demo"], n_trials=2,
                                    results_dir=tmp, saved_model_dir=tmp)
            with patch("src.hyperparam_tuning.other_tuning.load_train_val", return_value=data), \
                    patch("src.hyperparam_tuning.other_tuning.load_test") as test:
                tune(config)
                test.assert_not_called()
            self.assertEqual(len(pd.read_csv(Path(tmp) / "summary.csv")), 2)
            for name in ("gmm", "agglomerative"):
                model, meta = load_frozen(config, "demo", name, 1)
                history = pd.read_csv(Path(tmp) / name / "fold1/demo.csv")
                self.assertEqual(len(history), 2)
                self.assertEqual(meta["val"]["S0"], history["val.S0"].max())
                self.assertEqual(meta["best_trial"], history["val.S0"].idxmax())
                self.assertEqual(len(set(model.predict(X))), 3)
