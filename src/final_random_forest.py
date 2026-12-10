import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
from data_prep import X_train, X_val, X_test, y_train, y_val, y_test

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

#Réunion de Train et Validation
X_train_full = pd.concat([X_train, X_val], axis=0)
y_train_full = pd.concat([y_train, y_val], axis=0)


#Meilleurs hyperparamètres du Random Forest (trial_24)
best_params = {
    "n_estimators": 258,
    "max_depth": 11,
    "min_samples_split": 13,
    "min_samples_leaf": 4,
    "max_features": "log2",
    "class_weight": "balanced",
    "random_state": 42,
}



#Entraînement sur Train + Validation et évaluation sur Test
with mlflow.start_run(run_name="final_RandomForest") as run:
    final_model = RandomForestClassifier(**best_params)
    final_model.fit(X_train_full, y_train_full)

    y_test_pred = final_model.predict(X_test)
    y_test_proba = final_model.predict_proba(X_test)[:, 1]

    test_metrics = {
        "test_accuracy": accuracy_score(y_test, y_test_pred),
        "test_precision": precision_score(y_test, y_test_pred),
        "test_recall": recall_score(y_test, y_test_pred),
        "test_f1_score": f1_score(y_test, y_test_pred),
        "test_roc_auc": roc_auc_score(y_test, y_test_proba),
    }

    mlflow.log_params(best_params)
    mlflow.log_metrics(test_metrics)

    model_info = mlflow.sklearn.log_model(
        final_model,
        name="best_random_forest_model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )

    #Enregistrement dans le MLflow Registry
    registered_model = mlflow.register_model(
        model_uri=model_info.model_uri,
        name="Telco_Churn_RandomForest",
    )

print("Métriques finales sur Test :", test_metrics)
print("Modèle enregistré :", registered_model.name, "version", registered_model.version)