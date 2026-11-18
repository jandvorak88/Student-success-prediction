from data_loader import DataLoader
from data_preprocessor import DataPreprocessor

def main():
    loader = DataLoader("data/data.csv")
    studenti = loader.load_data()

    #print("Počet studentů:", len(studenti))
    #print("Počet sloupců:", len(studenti.columns))
    #print(studenti.head())
    #print("\nRozložení studentů podle výsledku:")
    #print(studenti["Target"].value_counts())
    #print("\nPočet chybějících hodnot:")
    #print(studenti.isnull().sum().sum())

    preprocessor = DataPreprocessor("Target")
    X, y = preprocessor.split_features_target(studenti)
    X_train, X_test, y_train, y_test = preprocessor.split_train_test(X, y)

    print("Trénovací data:", X_train.shape)
    print("Testovací data:", X_test.shape)

    print("\nTrénovací množina:")
    print(y_train.value_counts(normalize=True))

    print("\nTestovací množina:")
    print(y_test.value_counts(normalize=True))

    print("\nRozměry vstupních dat:", X.shape)
    print("Rozměry cílové proměnné:", y.shape)

if __name__ == "__main__":
    main()
