# Import standardních knihoven
import unittest

# Import vlastních tříd
from base_model import BaseModel
from decision_tree_model import DecisionTreeModel
from logistic_regression_model import LogisticRegressionModel
from baseline_model import BaselineModel

# Třída pro testování modelů strojového učení
class TestModels(unittest.TestCase):

# === 1. PŘÍPRAVA DAT PRO TESTOVÁNÍ ===
    def setUp(self):

        self.X_train = [
            [1, 2],
            [2, 3],
            [5, 6],
            [6, 7],
            [9, 10],
            [10, 11]
        ]

        self.y_train = [
            "Dropout",
            "Dropout",
            "Enrolled",
            "Enrolled",
            "Graduate",
            "Graduate"
        ]

        self.X_test = [
            [1, 3],
            [5, 7],
            [9, 11]
        ]

# === 2. TEST ABSTRAKTNÍ TŘÍDY ===
    def test_abstract_base_model(self):

        with self.assertRaises(TypeError):
            BaseModel()

# === 3. TEST TRÉNOVÁNÍ A PREDIKCE MODELŮ ===
    def test_train_predict(self):

        models = [
            DecisionTreeModel(),
            LogisticRegressionModel(),
            BaselineModel()
        ]

        for model in models:
            model.train(self.X_train, self.y_train)

            predictions = model.predict(self.X_test)

            # Kontrola počtu predikcí
            self.assertEqual(len(predictions), len(self.X_test))

            # Kontrola platnosti predikcí
            for prediction in predictions:
                self.assertIn(prediction, self.y_train)

# === 4. TEST PREDIKOVANÝCH PRAVDĚPODOBNOSTÍ ==
    def test_predict_proba(self):

        models = [
            DecisionTreeModel(),
            LogisticRegressionModel(),
            BaselineModel()                    
        ]

        for model in models:

            model.train(self.X_train, self.y_train)

            probabilities = model.predict_proba(self.X_test)

            # Kontrola rozměrů výsledku
            self.assertEqual(
                probabilities.shape, (len(self.X_test), 3)
            )

            # Kontrola platnosti pravděpodobností
            for row in probabilities:

                for probability in row:
                    self.assertTrue(0 <= probability <= 1)

                # Součet pravděpodobností musí být 1
                self.assertAlmostEqual(sum(row), 1.0)

# === 5. TEST CÍLOVÝCH TŘÍD ===
    def test_get_classes(self):

        models = [
            DecisionTreeModel(),
            LogisticRegressionModel(),
            BaselineModel()
        ]

        for model in models:

            model.train(self.X_train, self.y_train)

            classes = model.get_classes()

            # Kontrola cílových tříd
            self.assertEqual(
                list(classes),
                ["Dropout", "Enrolled", "Graduate"]
            )