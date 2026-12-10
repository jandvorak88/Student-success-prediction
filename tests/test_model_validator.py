import unittest

from data_loader import DataLoader
from data_preprocessor import DataPreprocessor
from model_validator import ModelValidator
from decision_tree_model import DecisionTreeModel


class TestModelValidator(unittest.TestCase):

    # === 1. PŘÍPRAVA TESTOVACÍCH DAT ===
    def setUp(self):

        loader = DataLoader("data/data.csv")
        studenti = loader.load_data()

        preprocessor = DataPreprocessor("Target")
        X, y = preprocessor.split_features_target(studenti)

        self.X_train, _, self.y_train, _ = preprocessor.split_train_test(X, y)

        self.validator = ModelValidator()

    # === 2. TEST KŘÍŽOVÉ VALIDACE ===
    def test_cross_validation(self):

        score = self.validator.cross_validate(
            DecisionTreeModel,
            self.X_train,
            self.y_train,
            max_depth=5
        )

        self.assertTrue(0 <= score <= 1)

# === 3. TEST KŘIVEK UČENÍ ===
    def test_learning_curve(self):

        sizes, train_scores, val_scores = (
            self.validator.calculate_learning_curve(
                DecisionTreeModel,
                self.X_train,
                self.y_train,
                max_depth=5
            )
        )

        # Kontrola velikostí trénovacích množin
        self.assertEqual(sizes, [0.2, 0.4, 0.6, 0.8, 1.0])

        # Kontrola počtu výsledků
        self.assertEqual(len(train_scores), len(sizes))
        self.assertEqual(len(val_scores), len(sizes))

        # Kontrola rozsahu hodnot F1-score
        for score in train_scores:
            self.assertTrue(0 <= score <= 1)

        for score in val_scores:
            self.assertTrue(0 <= score <= 1)