# Import externích knihoven
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split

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

        # Seznam výsledků jednotlivých validací
        scores = []

        # Rozdělení dat na trénovací a validační části
        for train_index, val_index in self._cv.split(X, y):
            X_train = X.iloc[train_index]
            X_val = X.iloc[val_index]

            y_train = y.iloc[train_index]
            y_val = y.iloc[val_index]

            # Inicializace a naučení preprocessoru
            # Pouze na trénovacích datech (prevence data leakage)
            preprocessor = DataPreprocessor("Target")
            preprocessor.fit(X_train)

            # Transformace trénovacích a validačních dat
            X_train_final = preprocessor.transform(X_train)
            X_val_final = preprocessor.transform(X_val)

            # Vytvoření a trénování modelu se zadanými hyperparametry
            model = model_class(**model_params)
            model.train(X_train_final, y_train)

            # Predikce na validačních datech
            predictions = model.predict(X_val_final)

            # Výpočet a uložení F1-score aktuální validace
            f1 = self._evaluator.calculate_f1(y_val, predictions)
            scores.append(f1)

        # Výpočet a vrácení průměrného F1-score
        mean_score = sum(scores) / len(scores)
        return mean_score

# === 3. KŘIVKY UČENÍ ===

    def calculate_learning_curve(self, model_class, X, y, **model_params):

        # Podíly využitých trénovacích dat
        train_sizes = [0.2, 0.4, 0.6, 0.8, 1.0]

        # Seznamy výsledků trénování a validace
        train_scores = []
        val_scores = []

        # Postupné zvyšování množství trénovacích dat
        for size in train_sizes:

            fold_train_scores = []
            fold_val_scores = []

            # Pětidílná křížová validace
            for train_index, val_index in self._cv.split(X, y):

                X_train = X.iloc[train_index]
                X_val = X.iloc[val_index]

                y_train = y.iloc[train_index]
                y_val = y.iloc[val_index]

                # Výběr požadovaného množství trénovacích dat
                if size < 1.0:
                    X_train, _, y_train, _ = train_test_split(
                        X_train,
                        y_train,
                        train_size=size,
                        random_state=42,
                        stratify=y_train
                    )

                # Předzpracování vybraných trénovacích dat
                preprocessor = DataPreprocessor("Target")
                preprocessor.fit(X_train)

                X_train_final = preprocessor.transform(X_train)
                X_val_final = preprocessor.transform(X_val)

                # Vytvoření a trénování modelu
                model = model_class(**model_params)
                model.train(X_train_final, y_train)

                # Predikce na trénovacích a validačních datech
                train_predictions = model.predict(X_train_final)
                val_predictions = model.predict(X_val_final)

                # Výpočet F1-score
                train_f1 = self._evaluator.calculate_f1(
                    y_train, train_predictions
                )

                val_f1 = self._evaluator.calculate_f1(
                    y_val, val_predictions
                )

                # Uložení výsledků aktuální validace
                fold_train_scores.append(train_f1)
                fold_val_scores.append(val_f1)

            # Výpočet průměrného F1-score pro aktuální velikost dat
            train_scores.append(
                sum(fold_train_scores) / len(fold_train_scores)
            )

            val_scores.append(
                sum(fold_val_scores) / len(fold_val_scores)
            )

        # Vrácení výsledků křivek učení
        return train_sizes, train_scores, val_scores