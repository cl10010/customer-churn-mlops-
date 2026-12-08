# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 11:21:33 2026

@author: clara
"""
import mlflow
import mlflow.sklearn
import optuna
import matplotlib.pyplot as plt
from data_prep import X_train, X_val, y_train, y_val
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,ConfusionMatrixDisplay,RocCurveDisplay

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
        model = RandomForestClassifier(**params, random_state=42)

        # Train
        model.fit(X_train, y_train)

        # Validation
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)  # ROC 2 colonnes : [:, 0] = classe 0, [:, 1] = classe 1

        # Calculer metriques d'evaluation
        metriques = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred),
            "recall": recall_score(y_val, y_pred),
            "f1_score": f1_score(y_val, y_pred),
            "roc_auc": roc_auc_score(y_val, y_proba[:, 1]),
        }

        # Enregistrement dans mlflow
        mlflow.log_params(params)
        mlflow.log_metrics(metriques)
        mlflow.sklearn.log_model(model, name="random_forest_model",skops_trusted_types=["sklearn.tree._tree.Tree"],)

        # Création et sauvegarde des artefacts
        ConfusionMatrixDisplay.from_predictions(y_val, y_pred,display_labels=["non_churn", "churn"])
        plt.savefig("confusion_matrix.png")
        plt.close()
        mlflow.log_artifact("confusion_matrix.png")

        fig, ax = plt.subplots()
        RocCurveDisplay.from_predictions(y_val == 0, y_proba[:, 0], name="non_churn (classe 0)",ax=ax)
        RocCurveDisplay.from_predictions(y_val == 1, y_proba[:, 1], name="churn (classe 1)",ax=ax)
        plt.savefig("roc_curve.png")
        plt.close()
        mlflow.log_artifact("roc_curve.png")

        trial.set_user_attr("run_id", child_run.info.run_id)

        return metriques["f1_score"]


with mlflow.start_run(run_name="study_RandomForest") as run:
    n_trials = 30
    mlflow.log_param("n_trials", n_trials)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    # Enregistrement du meilleur trial
    mlflow.log_params(study.best_trial.params)
    mlflow.log_metrics({"best_f1_score": study.best_value})

    if best_run_id := study.best_trial.user_attrs.get("run_id"):
        mlflow.log_param("best_child_run_id", best_run_id)
        
print("Meilleurs hyperparamètres :", study.best_params)
print("Meilleur F1-score :", study.best_value)