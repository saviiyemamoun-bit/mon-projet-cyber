from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Chargement des données brutes
df = pd.read_csv(ROOT / "data/raw/dataset.csv")

# Nettoyage des données
df = df.drop_duplicates().dropna()

# Sauvegarde des données nettoyées
df.to_csv(ROOT / "data/processed/clean.csv", index=False)

print("Nettoyage terminé :", df.shape)