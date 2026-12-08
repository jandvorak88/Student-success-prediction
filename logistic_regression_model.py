# Import externích knihoven
from sklearn.linear_model import LogisticRegression

# Import vlastních tříd
from base_model import BaseModel

# Třída modelu logistické regrese
class LogisticRegressionModel(BaseModel):

# === 1. INICIALIZACE OBJEKTU ===
    # Konstruktor - vytvoření modelu logistické regrese
    def __init__(self, C=1.0, max_iter=1000):
        self._model = LogisticRegression(
            C=C,
            max_iter=max_iter
        )

# === 2. TRÉNOVÁNÍ MODELU ===
    # Naučení logistické regrese na trénovacích datech
    def train(self, X_train, y_train):
        self._model.fit(X_train, y_train)

# === 3. PREDIKCE VÝSLEDKŮ ===
    # Predikce výsledků studia pomocí naučeného modelu
    def predict(self, X):
        return self._model.predict(X)

    # Predikce pravděpodobností jednotlivých tříd
    def predict_proba(self, X):
        return self._model.predict_proba(X)

    # Získání pořadí cílových tříd
    def get_classes(self):
        return self._model.classes_