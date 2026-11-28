# Import externích knihoven
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.sparse import hstack

# Třída pro přípravu dat před trénováním modelu
class DataPreprocessor:

# === 1. INICIALIZACE OBJEKTU ===

     # Konstruktor - inicializuje atributy objektu,
     # vytváří encoder a scaler a definuje skupiny proměnných
    def __init__(self, target_column):          
        self.target_column = target_column

        # Interní objekty pro kódování a standardizaci
        # Uchovávají naučené parametry pro pozdější transformaci dat
        self._encoder = OneHotEncoder(handle_unknown="ignore")
        self._scaler = StandardScaler()

         # Seznam kategoriálních proměnných pro One-Hot Encoding
        self.categorical_columns = [                                    
                "Marital status",
                "Application mode",
                "Course",
                "Previous qualification",
                "Nacionality",
                "Mother's qualification",
                "Father's qualification",
                "Mother's occupation",
                "Father's occupation"
            ]
        
        # Seznam číselných proměnných pro standardizaci
        self.numerical_columns = [
                "Application order",
                "Previous qualification (grade)",
                "Admission grade",
                "Age at enrollment",
                "Curricular units 1st sem (credited)",
                "Curricular units 1st sem (enrolled)",
                "Curricular units 1st sem (evaluations)",
                "Curricular units 1st sem (approved)",
                "Curricular units 1st sem (grade)",
                "Curricular units 1st sem (without evaluations)",
                "Curricular units 2nd sem (credited)",
                "Curricular units 2nd sem (enrolled)",
                "Curricular units 2nd sem (evaluations)",
                "Curricular units 2nd sem (approved)",
                "Curricular units 2nd sem (grade)",
                "Curricular units 2nd sem (without evaluations)",
                "Unemployment rate",
                "Inflation rate",
                "GDP"
            ]

# === 2. ODDĚLENÍ VSTUPNÍCH A CÍLOVÝCH PROMĚNNÝCH ===
        
    # Oddělí vstupní proměnné X od cílové proměnné y
    def split_features_target(self, data):          
        X = data.drop(columns=[self.target_column])
        y = data[self.target_column]

        return X,y

# === 3. ROZDĚLENÍ DAT ===

    # Rozdělí data na 80 % trénovacích a 20 % testovacích
    def split_train_test(self, X, y):            
        return train_test_split(
            X, y, 
            test_size=0.2,               # 20 % dat na testování
            random_state=42,             # Stejné náhodné rozdělení při každém spuštění
            stratify=y)                  # Zachování poměru jednotlivých tříd

# === 4. PŘÍPRAVA NÁSTROJŮ PRO PŘEDZPRACOVÁNÍ ===

    # Naučení encoderu na trénovacích datech
    # Zjistí a uloží existující kategorie jednotlivých proměnných
    def _fit_encoder(self, X_train):              
        self._encoder.fit(X_train[self.categorical_columns])

    # Příprava standardizace číselných proměnných
    # Vypočítá a uloží průměry a odchylky pro standardizaci
    def _fit_scaler(self, X_train):
        self._scaler.fit(X_train[self.numerical_columns])

# === 5. SPOLEČNÉ NAUČENÍ NÁSTROJŮ ===

    # Zavolá metody pro naučení encoderu a scaleru
    # Naučené parametry zůstávají uloženy uvnitř objektu
    # Metoda nemění vstupní data a nevrací žádný výsledek
    def fit(self, X_train):
        self._fit_encoder(X_train)
        self._fit_scaler(X_train)

        # Určení a uložení binárních proměnných
        self._binary_columns = X_train.columns.drop(
            self.categorical_columns + self.numerical_columns
        )

# === 6. TRANSFORMACE VSTUPNÍCH DAT ===

    # Upraví vstupní data podle dříve naučených parametrů
    # Stejná pravidla platí pro trénovací i testovací data
    def transform(self, X):

        # Kódování kategoriálních proměnných
        X_encoded = self._encoder.transform(X[self.categorical_columns])

        # Standardizace číselných proměnných
        X_scaled = self._scaler.transform(X[self.numerical_columns])

        # Výběr binárních proměnných
        X_binary = X[self._binary_columns]

        # Spojení všech skupin proměnných do výsledné matice
        X_final = hstack([
            X_encoded,
            X_scaled,
            X_binary
        ], format="csr")

        # Vrácení kompletně předzpracovaných dat
        return X_final
