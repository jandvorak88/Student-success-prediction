# Import externích knihoven
from sklearn.tree import DecisionTreeClassifier

# Import vlastních tříd
from base_model import BaseModel

# Třída modelu rozhodovacího stromu
class DecisionTreeModel(BaseModel):

# === 1. INICIALIZACE OBJEKTU ===
    # Konstruktor - vytvoření modelu rozhodovacího stromu
    def __init__(self, max_depth=None, min_samples_leaf=1):
        self._model = DecisionTreeClassifier(
            random_state=42,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf
        )    

# === 2. TRÉNOVÁNÍ MODELU ===
    # Naučení rozhodovacího stromu na trénovacích datech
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