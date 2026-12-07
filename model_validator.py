# Import externích knihoven
from sklearn.model_selection import StratifiedKFold

# Import vlastních tříd
from data_preprocessor import DataPreprocessor
from model_evaluator import ModelEvaluator

# Třída pro křížovou validaci modelů
class ModelValidator:

 # === 1. INICIALIZACE OBJEKTU ===
    def __init__(self, n_splits=5):
        self._cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )
        self._evaluator = ModelEvaluator()

# === 2. KŘÍŽOVÁ VALIDACE MODELU ===
    def cross_validate(self, model_class, X, y, **model_params):
        scores = []

        for train_index, val_index in self._cv.split(X, y):
            X_train = X.iloc[train_index]
            X_val = X.iloc[val_index]

            y_train = y.iloc[train_index]
            y_val = y.iloc[val_index]

            preprocessor = DataPreprocessor("Target")
            preprocessor.fit(X_train)

            X_train_final = preprocessor.transform(X_train)
            X_val_final = preprocessor.transform(X_val)

            model = model_class(**model_params)
            model.train(X_train_final, y_train)

            predictions = model.predict(X_val_final)

            f1 = self._evaluator.calculate_f1(y_val, predictions)
            scores.append(f1)

        mean_score = sum(scores) / len(scores)
        return mean_score