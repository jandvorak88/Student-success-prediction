from data_loader import DataLoader

def main():
    loader = DataLoader("data/data.csv")
    studenti = loader.load_data()

    print("Počet studentů:", len(studenti))
    print("Počet sloupců:", len(studenti.columns))
    print(studenti.head())

if __name__ == "__main__":
    main()
