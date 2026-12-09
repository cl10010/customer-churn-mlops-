# customer-churn-mlops-

TP MLOps : prédiction du désabonnement des clients (dataset Telco Customer Churn) avec GitHub, Optuna et MLflow.

## Récupérer les données nettoyées

Le dataset n'est pas sur le dépôt (dossier `data/` dans le `.gitignore`), chacune le télécharge sur son ordi.

1. Télécharger **Telco Customer Churn** sur Kaggle (fichier `WA_Fn-UseC_-Telco-Customer-Churn.csv`).
2. Le mettre dans le dossier `data/` du projet.
3. Dans `src/data_prep.py`, ligne 13, **modifier le chemin du `read_csv`** avec le chemin sur son ordi :
   ```python
   df = pd.read_csv(r"C:\Users\<votre_nom>\customer-churn-mlops-\data\WA_Fn-UseC_-Telco-Customer-Churn.csv")
   ```
4. Lancer `src/data_prep.py` (F5 dans Spyder) pour vérifier. On doit obtenir :
   ```
   Train : (4225, 23)
   Validation : (1409, 23)
   Test : (1409, 23)
   ```
5. Dans son script Optuna, récupérer les données avec :
   ```python
   from data_prep import X_train, X_val, X_test, y_train, y_val, y_test
   ```

⚠️ Ne pas committer `data_prep.py` après avoir changé le chemin (pas de `git add` dessus), sinon le chemin de l'autre est écrasé.

## Ce que fait `data_prep.py`

- `TotalCharges` : 11 valeurs contiennent un espace `" "` → converties en NaN avec `pd.to_numeric`, puis remplacées par 0 (clients avec `tenure = 0`, ils n'ont encore rien payé)
- Suppression de `customerID`
- `Churn` encodé avec `LabelEncoder` (No → 0, Yes → 1)
- Variables catégorielles encodées avec `get_dummies`
- Suppression des 7 colonnes redondantes `No internet service` / `No phone service`
- Découpage train / validation / test (60 / 20 / 20) avec `stratify=y` et `random_state=42` → mêmes données pour les deux
- Pas de normalisation ici : elle est faite dans le Pipeline (`StandardScaler`) pour éviter la fuite de données

## Configuration du serveur MLflow

1. Créer et activer l'environnement :
   ```bash
   conda create -n mlflow-env -c conda-forge python=3.12 spyder -y
   conda activate mlflow-env
   pip install -r requirements.txt
   ```
2. Lancer le serveur **depuis le dossier du projet** (les runs sont stockés dans ce dossier) :
   ```bash
   mlflow ui
   ```
3. Ouvrir http://127.0.0.1:5000. Les scripts s'y connectent avec :
   ```python
   mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
   mlflow.set_experiment("Telco_Customer_Churn_Optuna")
   ```

## Reproduire les résultats

Lancer les scripts depuis le dossier `src/`, le serveur MLflow étant démarré :

| Étape | Script | Résultat dans MLflow |
| --- | --- | --- |
| Optimisation Random Forest (30 trials) | `optuna_random_forest.py` | run parent `study_RandomForest` |
| Optimisation Logistic Regression (30 trials) | `optuna_logistic_regression.py` | run parent `study_LogisticRegression` |
| Modèle final (meilleur modèle) | `final_random_forest.py` | run `final_RandomForest` + modèle `Telco_Churn_RandomForest` dans le Model Registry |

## Meilleur modèle

Random Forest (trial 24 de `study_RandomForest`), meilleur F1-score sur la validation :
`n_estimators=258`, `max_depth=11`, `min_samples_split=13`, `min_samples_leaf=4`, `max_features="log2"`, `class_weight="balanced"`, `random_state=42`.

`final_random_forest.py` le réentraîne sur train + validation, l'évalue une seule fois sur le test, puis l'enregistre dans le MLflow Model Registry sous le nom `Telco_Churn_RandomForest`.
