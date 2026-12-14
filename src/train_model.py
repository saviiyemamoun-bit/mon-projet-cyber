from pathlib import Path
import json
import numpy as np
import pandas as pd
from decision_tree import DecisionTreeScratch

ROOT = Path(__file__).resolve().parents[1]

# Chargement des données nettoyées
df = pd.read_csv(ROOT / "data/processed/clean.csv")

# Découpage Train/Test (80% / 20%)
np.random.seed(42)
idx = np.random.permutation(len(df))
split = int(0.8 * len(df))

X = df.drop(columns=["label"]).values
y = df["label"].values

X_tr, X_te = X[idx[:split]], X[idx[split:]]
y_tr, y_te = y[idx[:split]], y[idx[split:]]

# Entraînement du modèle
clf = DecisionTreeScratch(max_depth=5).fit(X_tr, y_tr)

# Prédiction
preds = clf.predict(X_te)

# Évaluation
accuracy = np.mean(preds == y_te)
print("Exactitude (Accuracy) :", round(accuracy, 4))

# Sauvegarde du modèle entraîné
model_path = ROOT / "models" / "decision_tree.json"
model_path.parent.mkdir(parents=True, exist_ok=True)

with open(model_path, "w", encoding="utf-8") as f:
    json.dump(clf.tree, f, indent=4)

print("Modèle sauvegardé :", model_path)