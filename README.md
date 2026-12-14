# Data Science et Intelligence Artificielle pour la Cybersécurité

## 1. Présentation du projet

Ce projet est réalisé dans le cadre du Master 1 Cryptographie.
Il porte sur l'application de la Data Science et du Machine Learning
à la détection d'intrusions informatiques.

## 2. Objectifs

- Générer un jeu de données synthétiques.
- Explorer et nettoyer les données.
- Extraire des attributs pertinents pour la cybersécurité.
- Implémenter un arbre de décision from scratch.
- Entraîner et évaluer le modèle.
- Garantir la reproductibilité du projet.

## 3. Structure du projet

- `data/raw/` : données brutes.
- `data/processed/` : données nettoyées.
- `notebooks/` : exploration et analyse des données.
- `src/` : scripts Python et algorithme de classification.
- `models/` : sauvegarde du modèle entraîné.
- `requirements.txt` : dépendances Python.

## 4. Installation

Créer un environnement virtuel :

```bash
python -m venv .venv
```

Activation sous Windows (PowerShell) :

```powershell
.\.venv\Scripts\Activate.ps1
```

Activation sous Linux ou macOS :

```bash
source .venv/bin/activate
```

Installer les dépendances :

```bash
python -m pip install -r requirements.txt
```

## 5. Exécution du projet

1. Ouvrir le projet dans VS Code.
2. Sélectionner l'interpréteur Python de l'environnement virtuel.
3. Exécuter toutes les cellules du notebook `00_cours_S1.ipynb`.
4. Exécuter les commandes suivantes depuis la racine du projet :

```bash
python src/data_prep.py
python src/train_model.py
```

## 6. Résultats

Le modèle DecisionTreeScratch obtient une exactitude de 100 %
sur les données synthétiques de test.

Le modèle entraîné est sauvegardé dans
`models/decision_tree.json`.

## 7. Limites

Les données utilisées sont synthétiques.
Les performances obtenues ne garantissent pas une efficacité
équivalente sur des données réelles de cybersécurité.

## 8. Reproductibilité

Une graine aléatoire fixe (42) est utilisée pour la génération
des données et le découpage Train/Test.

Les chemins sont relatifs au projet et les dépendances sont
définies dans le fichier requirements.txt.