"""
main.py
=======
Point d'entrée du pipeline : expose une fonction par étape (utilisées par
pipeline_prefect.py) et une interface en ligne de commande (CLI).

Exemples :
    python3 main.py --prepare
    python3 main.py --train
    python3 main.py --evaluate
    python3 main.py --predict
    python3 main.py --all
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"

# Client exemple (mêmes valeurs que la cellule de prédiction du notebook)
EXAMPLE_CLIENT = {
    "CreditScore": 850,
    "Gender": "Female",
    "Age": 43,
    "Tenure": 2,
    "Balance": 125510.82,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 79084.10,
}


# --------------------------------------------------------------------------
# Fonctions d'étapes (appelées par la CLI et par les tasks Prefect)
# --------------------------------------------------------------------------
def run_prepare(data_path=DATA_PATH):
    """Préparer les données et les renvoyer sous forme de dictionnaire."""
    x_train, x_test, y_train, y_test, scaler, encoder, features = prepare_data(data_path)
    print(f"x_train : {x_train.shape} | x_test : {x_test.shape}")
    return {
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "encoder": encoder,
        "features": features,
    }


def run_train(data):
    """Entraîner le modèle sur les données préparées."""
    model = train_model(data["x_train"], data["y_train"])
    print("Modèle entraîné.")
    return model


def run_save(model, data, model_path=MODEL_PATH):
    """Sauvegarder le modèle avec le scaler, l'encoder et l'ordre des features."""
    save_model(model, data["scaler"], data["encoder"], data["features"], model_path)
    return model_path


def run_load(model_path=MODEL_PATH):
    """Charger le modèle sauvegardé."""
    return load_model(model_path)


def run_evaluate(artifact, data):
    """Évaluer le modèle chargé sur le jeu de test."""
    return evaluate_model(artifact["model"], data["x_test"], data["y_test"])


def run_predict(artifact, client=None):
    """Prédire pour un client (le client exemple par défaut)."""
    client = client or EXAMPLE_CLIENT
    result = predict(artifact, client)
    print("Prédiction :", "va quitter la banque (1)" if result == 1 else "reste client (0)")
    return result


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    """Lire les arguments CLI et exécuter les étapes demandées."""
    parser = argparse.ArgumentParser(description="Pipeline ML - Customer Churn")
    parser.add_argument("--data", default=DATA_PATH, help="chemin du fichier CSV")
    parser.add_argument("--model", default=MODEL_PATH, help="chemin du modèle joblib")
    parser.add_argument("--prepare", action="store_true", help="préparer les données")
    parser.add_argument("--train", action="store_true", help="entraîner et sauvegarder")
    parser.add_argument("--evaluate", action="store_true", help="évaluer le modèle sauvegardé")
    parser.add_argument("--predict", action="store_true", help="prédire pour un client exemple")
    parser.add_argument("--all", action="store_true", help="exécuter tout le pipeline")
    args = parser.parse_args()

    if not any([args.prepare, args.train, args.evaluate, args.predict, args.all]):
        parser.print_help()
        return

    data = None
    if args.prepare or args.train or args.evaluate or args.all:
        print("\n=== Préparation des données ===")
        data = run_prepare(args.data)

    if args.train or args.all:
        print("\n=== Entraînement + sauvegarde ===")
        model = run_train(data)
        run_save(model, data, args.model)

    if args.evaluate or args.all:
        print("\n=== Chargement + évaluation ===")
        run_evaluate(run_load(args.model), data)

    if args.predict or args.all:
        print("\n=== Prédiction ===")
        run_predict(run_load(args.model))


if __name__ == "__main__":
    main()
