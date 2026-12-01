"""
Tests de l'API FastAPI (exécutés par pytest).

Lancer : pytest -q tests/
"""

import os
import sys

import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import app  # noqa: E402

CLIENT = {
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


@pytest.fixture(scope="module")
def api():
    """Client de test (déclenche le chargement du modèle au démarrage)."""
    with TestClient(app) as test_client:
        yield test_client


def test_health(api):
    """La route /health répond."""
    response = api.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_ok(api):
    """Une requête valide renvoie 0 ou 1 et une probabilité."""
    if not api.get("/health").json()["model_loaded"]:
        pytest.skip("Aucun modèle entraîné : lancez d'abord le flow 'train'.")
    response = api.post("/predict", json=CLIENT)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0


def test_predict_invalid(api):
    """Une donnée invalide (Gender inconnu) est refusée avec une erreur 422."""
    response = api.post("/predict", json={**CLIENT, "Gender": "X"})
    assert response.status_code == 422
