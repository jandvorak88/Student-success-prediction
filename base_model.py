# Import externích knihoven
from abc import ABC, abstractmethod

# Abstraktní základní třída pro modely strojového učení
class BaseModel(ABC):

     # Trénování modelu
     @abstractmethod
     def train(self, X_train, y_train):
          pass

     # Predikce výsledků
     @abstractmethod
     def predict(self, X):
          pass

     # Získání pořadí cílových tříd
     @abstractmethod
     def get_classes(self):
        pass

     # Predikce pravděpodobností jednotlivých tříd
     @abstractmethod
     def predict_proba(self, X):
          pass