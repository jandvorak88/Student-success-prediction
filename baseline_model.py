# Import externích knihoven
from sklearn.dummy import DummyClassifier

# Import vlastních tříd
from base_model import BaseModel

# Třída referenčního modelu
class BaselineModel(BaseModel):

# === 1. INICIALIZACE OBJEKTU ===
    def __init__(self):
        self._model = DummyClassifier(strategy="most_frequent")

# === 2. TRÉNOVÁNÍ MODELU ===
    # Určení nejčastější kategorie v trénovacích datech
    def train(self, X_train, y_train):
        self._model.fit(X_train, y_train)

# === 3. PREDIKCE VÝSLEDKŮ ===
    # Predikce nejčastější kategorie
    def predict(self, X):
        return self._model.predict(X)

    # Predikce pravděpodobností jednotlivých tříd
    def predict_proba(self, X):
        return self._model.predict_proba(X)

    # Získání pořadí cílových tříd
    def get_classes(self):
        return self._model.classes_