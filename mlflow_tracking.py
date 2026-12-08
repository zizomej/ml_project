"""
mlflow_tracking.py
==================
Atelier 6 - Excellence : suivi des expériences avec le conteneur MLflow.

Entraîne le modèle, puis enregistre dans le serveur MLflow :
    - les hyperparamètres (n_estimators, random_state...) ;
    - les métriques (accuracy, precision, recall, f1, roc_auc) ;
    - le modèle (stocké et versionné dans le Model Registry).

Lancement :
    python mlflow_tracking.py                     (100 arbres)
    python mlflow_tracking.py --n-estimators 200
"""

import argparse
import os

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from model_pipeline import prepare_data, train_model

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = "customer-churn"
MODEL_NAME = "churn-random-forest"


def log_run(data_path="Churn_Modelling.csv", n_estimators=100, random_state=42):
    """Entraîner le modèle et enregistrer paramètres, métriques et modèle dans MLflow."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    x_train, x_test, y_train, y_test, _, _, features = prepare_data(data_path)

    with mlflow.start_run(run_name=f"rf-{n_estimators}-arbres") as run:
        model = train_model(x_train, y_train, n_estimators, random_state)
        y_pred = model.predict(x_test)
        y_proba = model.predict_proba(x_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
        mlflow.log_params(
            {
                "model": "RandomForestClassifier",
                "n_estimators": n_estimators,
                "random_state": random_state,
                "n_features": len(features),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_test[:2],
            registered_model_name=MODEL_NAME,
            # Modèle entraîné par nous-mêmes : on autorise le type Tree de scikit-learn
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print(f"Run MLflow : {run.info.run_id}")
        for name, value in metrics.items():
            print(f"  {name:<10} = {value:.4f}")
        print(f"Interface MLflow : {TRACKING_URI}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement suivi dans MLflow")
    parser.add_argument("--n-estimators", type=int, default=100, help="nombre d'arbres")
    parser.add_argument("--random-state", type=int, default=42, help="graine aléatoire")
    args = parser.parse_args()
    log_run(n_estimators=args.n_estimators, random_state=args.random_state)
