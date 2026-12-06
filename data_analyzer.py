# Import externích knihoven
import matplotlib.pyplot as plt


# Třída pro průzkumovou analýzu dat
class DataAnalyzer:

# === 1. INICIALIZACE OBJEKTU ===
    def __init__(self, data):
        self._data = data

# === 2. ZÁKLADNÍ ANALÝZA DAT ===
    def summarize(self):
        print("\n=== PRŮZKUMOVÁ ANALÝZA DAT ===")
        print("Počet studentů:", self._data.shape[0])
        print("Počet sloupců:", self._data.shape[1])
        print("Počet chybějících hodnot:",
              self._data.isnull().sum().sum())

# === 3. POPISNÁ STATISTIKA DAT ===
    def descriptive_statistics(self):
        columns = [
            "Age at enrollment",
            "Admission grade",
            "Curricular units 1st sem (approved)",
            "Curricular units 2nd sem (approved)",
            "Curricular units 1st sem (grade)",
            "Curricular units 2nd sem (grade)"
        ]

        print("\n=== POPISNÁ STATISTIKA ===")
        print(self._data[columns].describe().T.round(2))

# === 4. ROZLOŽENÍ CÍLOVÝCH TŘÍD ===
    def plot_target_distribution(self):
        target_counts = self._data["Target"].value_counts()

        plt.figure(figsize=(8, 5))
        target_counts.plot(kind="bar", rot=0)

        plt.title("Zastoupení cílových tříd")
        plt.xlabel("Výsledek studia")
        plt.ylabel("Počet studentů")
        plt.tight_layout()

# === 5. ROZLOŽENÍ ČÍSELNÝCH ATRIBUTŮ ===
    def plot_numerical_distributions(self):
        columns = [
            "Age at enrollment",
            "Admission grade",
            "Curricular units 1st sem (approved)",
            "Curricular units 2nd sem (approved)"
        ]

        self._data[columns].hist(
            bins=20,
            figsize=(12,8)
        )

        for ax in plt.gcf().axes:
            ax.set_xlabel("Hodnota")
            ax.set_ylabel("Počet studentů")
            ax.grid(False)
            ax.grid(axis="y", alpha=0.2)

        plt.suptitle("Rozložení číselných atributů")
        plt.tight_layout()

# === 6. KORELAČNÍ MATICE ===
    def plot_correlation_matrix(self):
        columns = [
            "Age at enrollment",
            "Admission grade",
            "Curricular units 1st sem (approved)",
            "Curricular units 2nd sem (approved)",
            "Curricular units 1st sem (grade)",
            "Curricular units 2nd sem (grade)"
        ]

        correlation = self._data[columns].corr()

        print("\n=== KORELAČNÍ MATICE ===")
        print(correlation.round(2))

        plt.figure(figsize=(10, 8))
        plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar(label="Korelační koeficient")

        plt.xticks(range(len(columns)), columns, rotation=45, ha="right")
        plt.yticks(range(len(columns)), columns)

        for i in range(len(columns)):
            for j in range(len(columns)):
                plt.text(j, i, f"{correlation.iloc[i, j]:.2f}",
                         ha="center", va="center")

        plt.title("Korelační matice")
        plt.tight_layout()

# === 7. ANALÝZA ODLEHLÝCH HODNOT ===
    def plot_outliers(self):
        columns = [
            "Age at enrollment",
            "Admission grade",
            "Curricular units 1st sem (approved)",
            "Curricular units 2nd sem (approved)"
        ]

        self._data[columns].plot(
            kind="box",
            subplots=True,
            layout=(2, 2),
            figsize=(12, 8)
        )

        plt.suptitle("Analýza odlehlých hodnot")
        plt.tight_layout()

 # === 8. POROVNÁNÍ CÍLOVÝCH TŘÍD ===
    def plot_target_comparison(self):
        columns = [
            "Curricular units 1st sem (approved)",
            "Curricular units 2nd sem (approved)"
        ]

        comparison = self._data.groupby("Target")[columns].mean()

        comparison.plot(kind="bar", figsize=(10, 6), rot=0)

        plt.title("Studijní výsledky podle cílových tříd")
        plt.xlabel("Výsledek studia")
        plt.ylabel("Průměrný počet splněných předmětů")
        plt.legend(["1. semestr", "2. semestr"])
        plt.tight_layout()