"""Protect source holdouts when training with synthetic augmentation."""

import unittest
import pandas as pd
from data_pipeline import ROOT, FEATURES, load_data, split_data


class DatasetPartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y = load_data(ROOT / "Churn_Modelling.csv")
        train, val, test, *_ = split_data(X, y, 42)
        cls.expected = [set(frame.index) for frame in [train, val, test]]
        cls.X = X.copy()
        cls.y = y.copy()
        cls.X["IsSynthetic"] = 0
        cls.X["DatasetSplit"] = "train"
        cls.X.loc[val.index, "DatasetSplit"] = "validation"
        cls.X.loc[test.index, "DatasetSplit"] = "test"
        cls.X["SourceRowIndex"] = cls.X.index
        cls.X["NeighborRowIndex"] = cls.X.index
        cls.donor = train.index[0]

    def augmented(self):
        row = self.X.loc[[self.donor]].copy()
        row.index = [len(self.X)]
        row["IsSynthetic"] = 1
        X = pd.concat([self.X, row])
        y = pd.concat([self.y, pd.Series([self.y.loc[self.donor]], index=row.index)])
        return X, y

    def test_fixed_holdouts_survive_changed_model_seed_and_exclude_metadata(self):
        X, y = self.augmented()
        train, val, test, *_ = split_data(X, y, 999)
        self.assertEqual(set(val.index), self.expected[1])
        self.assertEqual(set(test.index), self.expected[2])
        self.assertEqual(set(train.index), self.expected[0] | {len(self.X)})
        for part in [train, val, test]:
            self.assertEqual(part.columns.tolist(), FEATURES)

    def test_reject_synthetic_holdout_and_heldout_donors(self):
        for column, value in [("DatasetSplit", "validation"),
                              ("SourceRowIndex", next(iter(self.expected[2]))),
                              ("NeighborRowIndex", next(iter(self.expected[1])))]:
            with self.subTest(column=column):
                X, y = self.augmented()
                X.loc[len(self.X), column] = value
                with self.assertRaises(ValueError):
                    split_data(X, y, 42)

    def test_reject_random_split_of_synthetic_rows(self):
        X, y = self.augmented()
        with self.assertRaisesRegex(ValueError, "require fixed DatasetSplit"):
            split_data(X.drop(columns="DatasetSplit"), y, 42)

    def test_reject_original_source_reused_in_different_partitions(self):
        X, y = self.augmented()
        heldout = next(iter(self.expected[2]))
        X.loc[heldout, "SourceRowIndex"] = self.donor
        with self.assertRaisesRegex(ValueError, "unique across partitions"):
            split_data(X, y, 42)


if __name__ == "__main__":
    unittest.main()
