import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.pipeline.hyperparam_tuning.baseline import tune_fold
from src.pipeline.hyperparam_tuning.objective import score_split
from src.models import load_frozen_dir
from src.pipeline.embeddings.common import segmented_stopwords
from src.pipeline.embeddings.tfidf_svd import load_fitted


class BaselineTest(unittest.TestCase):
    def test_frozen_pair_reproduces_validation_without_test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config()
            config["tuning"]["results_dir"] = tmp
            config["split"]["output_dir"] = tmp
            config["paths"]["saved_model_dir"] = tmp
            config["hyperparams"]["tfidf_svd"].update(n_components=[3, 3], min_df=[2, 2])
            config["hyperparams"]["kmeans"]["n_clusters"] = [3, 3]
            fold = Path(tmp) / "fold1"
            fold.mkdir()
            train = ["football stadium", "chocolate pudding", "guitar concert"] * 4
            val = [text + " unseenword" if i % 3 == 0 else text for i, text in enumerate(train)]
            for part, texts in (("train", train), ("val", val)):
                pd.DataFrame({"seg_text": texts}).to_csv(fold / f"{part}.csv", index=False)

            study = tune_fold(config, "fold1", 2)
            pipe = load_fitted(config, "fold1")
            self.assertNotIn("unseenword", pipe["tfidf"].vocabulary_)
            model, meta = load_frozen_dir(fold / "kmean")
            for name in ("n_init", "tol"):
                self.assertEqual(model.get_params()[name], study.best_params[name])
                self.assertEqual(meta["params"][name], study.best_params[name])
            X = pipe.transform(val)
            scores = score_split(X, model.predict(X), val, segmented_stopwords(config)[0], config)
            self.assertEqual(scores, meta["val"])
            self.assertEqual(scores["S0"], study.best_value)
            self.assertEqual(meta["best_trial"], study.best_trial.number)
            self.assertFalse((Path(tmp) / "baseline.csv").exists())
            self.assertFalse((Path(tmp) / "kmeans").exists())
