# Import externích knihoven
from sklearn.tree import DecisionTreeClassifier

# Import vlastních tříd
from base_model import BaseModel

# Třída modelu rozhodovacího stromu
class DecisionTreeModel(BaseModel):

# === 1. INICIALIZACE OBJEKTU ===
    # Konstruktor - vytvoření modelu rozhoovacího stromu
    def __init__(self):
        self._model = DecisionTreeClassifier(random_state=42)    

# === 2. TRÉNOVÁNÍ MODELU ===
    # Naučení rozhodovacího stromu na trénovacích datech
    def train(self, X_train, y_train):
        self._model.fit(X_train, y_train)

# === 3. PREDIKCE VÝSLEDKŮ ===
    # Predikce výsledků studia pomocí naučeného modelu
    def predict(self, X):
        return self._model.predict(X)