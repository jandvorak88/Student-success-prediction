# Import externích knihoven
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Třída pro přípravu dat před trénováním modelu
class DataPreprocessor:
     # Konstruktor - uloží název cílového sloupce
    def __init__(self, target_column):          
        self.target_column = target_column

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
        
    # Oddělí vstupní proměnné X od cílové proměnné y
    def split_features_target(self, data):          
        X = data.drop(columns=[self.target_column])
        y = data[self.target_column]

        return X,y

    # Rozdělí dat na 80 % trénovacích a 20 % testovacích
    def split_train_test(self, X, y):            
        return train_test_split(
            X, y, 
            test_size=0.2,               # 20 % dat na testování
            random_state=42,             # Stejné náhodné rozdělení při každém spuštění
            stratify=y)                  # Zachování poměru jednotlivých tříd

    # Vytvoří a naučí encoder na trénovacích datech
    def fit_encoder(self, X_train):              
        
        encoder = OneHotEncoder(handle_unknown="ignore")
        encoder.fit(X_train[self.categorical_columns])
        return encoder

    # Příprava standardizace číselných proměnných
    def fit_scaler(self, X_train):

        scaler = StandardScaler()
        scaler.fit(X_train[self.numerical_columns])
        return scaler