"""
model_pipeline.py
=================
Atelier 2 - Modularisation du code (MLOps, ESPRIT)

Fonctions réutilisables du pipeline ML "Customer Churn" extraites du notebook
customer_churn.ipynb :

    prepare_data()   -> charger et prétraiter les données
    train_model()    -> entraîner le modèle (RandomForestClassifier)
    evaluate_model() -> évaluer les performances
    save_model()     -> sauvegarder le modèle (joblib)
    load_model()     -> charger un modèle sauvegardé
    predict()        -> prédire pour un nouveau client
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Constantes issues du notebook
TARGET = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]


def prepare_data(data_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """
    Charger et prétraiter les données.

    Étapes (reprises du notebook) :
      1. lecture du CSV ;
      2. suppression des doublons et des lignes vides ;
      3. encodage de 'Gender' avec LabelEncoder ;
      4. suppression des colonnes inutiles (RowNumber, CustomerId, Surname, Geography) ;
      5. séparation X / y puis train / test (80 % / 20 %) ;
      6. normalisation avec StandardScaler (fit sur le train uniquement).

    Returns:
        tuple: (x_train, x_test, y_train, y_test, scaler, encoder, feature_names)
    """
    df = pd.read_csv(data_path)

    # Nettoyage
    df = df.drop_duplicates().dropna()

    # Encodage de la variable catégorielle Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Suppression des colonnes non utiles
    df = df.drop(columns=COLUMNS_TO_DROP)

    # Séparation features / cible
    x = df.drop(columns=[TARGET])
    y = df[TARGET]
    feature_names = list(x.columns)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    # Normalisation : fit sur le train, transform sur le test
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    return x_train, x_test, y_train, y_test, scaler, encoder, feature_names


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîner un RandomForestClassifier et le renvoyer."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """
    Évaluer les performances du modèle sur le jeu de test.

    Returns:
        dict: accuracy, matrice de confusion et rapport de classification.
    """
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Accuracy : {accuracy * 100:.2f} %")
    print("Matrice de confusion :")
    print(matrix)
    print("Rapport de classification :")
    print(report)

    return {"accuracy": accuracy, "confusion_matrix": matrix, "report": report}


def save_model(model, scaler=None, encoder=None, feature_names=None, filename="classifier.joblib"):
    """
    Sauvegarder le modèle entraîné avec le scaler, l'encoder et l'ordre des
    features (joblib), pour prétraiter les nouvelles données de la même façon.
    """
    artifact = {
        "model": model,
        "scaler": scaler,
        "encoder": encoder,
        "feature_names": feature_names,
    }
    joblib.dump(artifact, filename)
    print(f"Modèle sauvegardé dans : {filename}")


def load_model(filename="classifier.joblib"):
    """
    Charger un modèle sauvegardé.

    Returns:
        dict: {'model', 'scaler', 'encoder', 'feature_names'}
    """
    artifact = joblib.load(filename)
    print(f"Modèle chargé depuis : {filename}")
    return artifact


def predict(artifact, client):
    """
    Prédire si un client va quitter la banque (1) ou non (0).

    Args:


        artifact (dict): résultat de load_model().

        client (dict): valeurs brutes du client (Gender en texte : "Male"/"Female").

    Returns:
        int: 0 (reste) ou 1 (quitte).
    """
    row = pd.DataFrame([client])
    row["Gender"] = artifact["encoder"].transform(row["Gender"])
    row = row[artifact["feature_names"]]
    row_scaled = artifact["scaler"].transform(row)
    return int(artifact["model"].predict(row_scaled)[0])


def predict_proba(artifact, client):
    """
    Probabilité que le client quitte la banque (classe 1).

    Args:
        artifact (dict): résultat de load_model().
        client (dict): valeurs brutes du client (Gender en texte : "Male"/"Female").

    Returns:
        float: probabilité entre 0 et 1.
    """
    row = pd.DataFrame([client])
    row["Gender"] = artifact["encoder"].transform(row["Gender"])
    row = row[artifact["feature_names"]]
    row_scaled = artifact["scaler"].transform(row)
    return float(artifact["model"].predict_proba(row_scaled)[0][1])
