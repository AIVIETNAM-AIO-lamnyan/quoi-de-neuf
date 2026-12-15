import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import load_config
from src.data.data_loader import FoldData
from src.pipeline.hyperparam_tuning.other_tuning import tune
from src.models import load_frozen


class OtherTuningTest(unittest.TestCase):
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
            with patch("src.pipeline.hyperparam_tuning.other_tuning.load_train_val", return_value=data) as train_val:
                tune(config)
                train_val.assert_called_once_with(config, "demo", 1)
            self.assertEqual(len(pd.read_csv(Path(tmp) / "summary.csv")), 2)
            for name in ("gmm", "agglomerative"):
                model, meta = load_frozen(config, "demo", name, 1)
                history = pd.read_csv(Path(tmp) / name / "fold1/demo.csv")
                self.assertEqual(len(history), 2)
                self.assertEqual(meta["val"]["S0"], history["val.S0"].max())
                self.assertEqual(meta["best_trial"], history["val.S0"].idxmax())
                self.assertEqual(len(set(model.predict(X))), 3)
