"""Regression and consistency checks for the Palmer Penguins snapshot."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import analysis as project


class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        with patch.object(project, "OUT", cls.folder):
            cls.data = project.prepare()
            project.associations(cls.data)
            cls.scores, cls.spectrum = project.principal_components(cls.data)
            cls.ld, cls.cm, cls.errors = project.classify(cls.data)

    def table(self, name):
        return pd.read_csv(self.folder / (name + ".csv"), index_col=0)

    def test_cleaning(self):
        self.assertEqual(len(self.data), 342)
        self.assertEqual(list(self.table("excluded_rows").index), [4, 272])
        self.assertEqual(self.data.sex.isna().sum(), 9)
        self.assertFalse(self.data[project.FEATURES].isna().any().any())

    def test_standardization(self):
        z = self.table("standardized")
        np.testing.assert_allclose(z.mean(), 0, atol=1e-8)
        np.testing.assert_allclose(z.std(), 1)
        np.testing.assert_allclose(z.cov(), self.table("correlations"))

    def test_pca(self):
        z = self.table("standardized")
        weights = self.table("pca_weights")
        np.testing.assert_allclose(self.scores @ weights.T, z, atol=1e-8)
        np.testing.assert_allclose(self.scores.cov(), np.diag(self.spectrum.eigenvalue), atol=1e-8)
        self.assertAlmostEqual(self.spectrum.share.sum(), 1)
        self.assertEqual(list(self.spectrum.eigenvalue > self.spectrum.null95),
                         [True, False, False, False])

    def test_independent_temporal_predictions(self):
        train = self.data.loc[self.data.year <= 2008]
        test = self.data.loc[self.data.year == 2009]
        self.assertEqual((len(train), len(test)), (223, 119))
        self.assertTrue(train.index.intersection(test.index).empty)
        # Full-rank LDA should give the same labels in the original units.
        direct = LinearDiscriminantAnalysis().fit(train[project.FEATURES], train.species)
        preds = self.table("predictions")
        np.testing.assert_array_equal(preds.index, test.index)
        np.testing.assert_array_equal(preds.predicted, direct.predict(test[project.FEATURES]))

    def test_metrics(self):
        preds = self.table("predictions")
        counts = pd.crosstab(preds.species, preds.predicted)
        np.testing.assert_array_equal(self.cm, counts)
        self.assertEqual(np.trace(self.cm), 118)
        self.assertAlmostEqual(self.table("holdout").loc["accuracy", "value"],
                               (preds.predicted == preds.species).mean())
        self.assertEqual(list(self.errors), [130])
        self.assertEqual(self.table("validation").groupby(level=0).size().tolist(), [5, 5, 5])


if __name__ == "__main__":
    unittest.main()
