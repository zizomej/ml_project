"""
Tests unitaires du pipeline (exécutés par pytest).

Lancer : pytest -q tests/
"""

import os
import sys

import pytest

# Permet d'importer model_pipeline.py depuis la racine du projet
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model_pipeline import (  # noqa: E402
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = os.path.join(ROOT, "Churn_Modelling.csv")


@pytest.fixture(scope="module")
def data():
    """Préparer les données une seule fois pour tous les tests."""
    return prepare_data(DATA_PATH)


def test_prepare_data_shapes(data):
    """80 % train / 20 % test et 9 features."""
    x_train, x_test, y_train, y_test, _, _, features = data
    assert x_train.shape[0] == 8000
    assert x_test.shape[0] == 2000
    assert x_train.shape[1] == len(features) == 9
    assert len(y_train) == 8000 and len(y_test) == 2000


def test_prepare_data_no_leak_columns(data):
    """Les identifiants et colonnes supprimées ne doivent pas être des features."""
    features = data[6]
    for col in ["RowNumber", "CustomerId", "Surname", "Geography", "Exited"]:
        assert col not in features


def test_train_and_accuracy(data):
    """Le modèle doit dépasser 80 % d'accuracy sur le test."""
    x_train, x_test, y_train, y_test, _, _, _ = data
    model = train_model(x_train, y_train, n_estimators=50)
    assert model.score(x_test, y_test) > 0.80


def test_save_load_predict(data, tmp_path):
    """Sauvegarde puis rechargement : la prédiction renvoie 0 ou 1."""
    x_train, _, y_train, _, scaler, encoder, features = data
    model = train_model(x_train, y_train, n_estimators=10)
    path = tmp_path / "model.joblib"
    save_model(model, scaler, encoder, features, str(path))
    artifact = load_model(str(path))
    client = {
        "CreditScore": 600,
        "Gender": "Male",
        "Age": 40,
        "Tenure": 3,
        "Balance": 60000.0,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 50000.0,
    }
    assert predict(artifact, client) in (0, 1)
