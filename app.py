"""
app.py
======
Atelier 4 - Exposition de la fonction predict() via FastAPI (MLOps, ESPRIT)

Routes :
    GET  /          -> informations sur l'API
    GET  /health    -> état de l'API et du modèle
    POST /predict   -> prédiction du churn pour un client
    POST /retrain   -> réentraînement avec de nouveaux hyperparamètres (perspective)

Lancement :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation interactive :
    http://127.0.0.1:8000/docs
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    predict_proba,
    prepare_data,
    save_model,
    train_model,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR / "classifier.joblib"))
DATA_PATH = os.getenv("DATA_PATH", str(BASE_DIR / "Churn_Modelling.csv"))

# Le modèle est gardé en mémoire : chargé une seule fois, pas à chaque requête
state = {"artifact": None}


@asynccontextmanager
async def lifespan(_app):
    """Charger le modèle depuis le disque au démarrage de l'API."""
    if Path(MODEL_PATH).exists():
        state["artifact"] = load_model(MODEL_PATH)
    else:
        print(f"ATTENTION : {MODEL_PATH} introuvable. Lancez d'abord le flow 'train'.")
    yield
    state["artifact"] = None


app = FastAPI(
    title="Customer Churn API",
    description="Prédit si un client va quitter la banque (modèle RandomForest).",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------
# Schémas des données (validation automatique par Pydantic)
# --------------------------------------------------------------------------
class Client(BaseModel):
    """Caractéristiques d'un client de la banque."""

    CreditScore: int = Field(..., ge=300, le=900, description="Score de crédit")
    Gender: Literal["Male", "Female"] = Field(..., description="Genre du client")
    Age: int = Field(..., ge=18, le=100, description="Âge")
    Tenure: int = Field(..., ge=0, le=10, description="Ancienneté (années)")
    Balance: float = Field(..., ge=0, description="Solde du compte")
    NumOfProducts: int = Field(..., ge=1, le=4, description="Nombre de produits")
    HasCrCard: int = Field(..., ge=0, le=1, description="Possède une carte (0/1)")
    IsActiveMember: int = Field(..., ge=0, le=1, description="Membre actif (0/1)")
    EstimatedSalary: float = Field(..., ge=0, description="Salaire estimé")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
            ]
        }
    }


class Prediction(BaseModel):
    """Réponse de /predict."""

    prediction: int
    label: str
    probability: float


class RetrainParams(BaseModel):
    """Hyperparamètres pour /retrain."""

    n_estimators: int = Field(100, ge=10, le=500, description="Nombre d'arbres")
    random_state: int = Field(42, description="Graine aléatoire")


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/")
def root():
    """Informations sur l'API."""
    return {"message": "Customer Churn API", "docs": "/docs"}


@app.get("/health")
def health():
    """Vérifier que l'API tourne et que le modèle est chargé."""
    return {"status": "ok", "model_loaded": state["artifact"] is not None}


@app.post("/predict", response_model=Prediction)
def predict_churn(client: Client):
    """Prédire si le client va quitter la banque (1) ou rester (0)."""
    if state["artifact"] is None:
        raise HTTPException(
            status_code=503,
            detail=f"Modèle non chargé ({MODEL_PATH} introuvable). Lancez le flow 'train'.",
        )
    try:
        data = client.model_dump()
        result = predict(state["artifact"], data)
        proba = predict_proba(state["artifact"], data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {exc}") from exc

    return Prediction(
        prediction=result,
        label="va quitter la banque" if result == 1 else "reste client",
        probability=round(proba, 4),
    )


@app.post("/retrain")
def retrain(params: RetrainParams):
    """Réentraîner le modèle avec de nouveaux hyperparamètres et le recharger."""
    try:
        x_train, x_test, y_train, y_test, scaler, encoder, features = prepare_data(DATA_PATH)
        model = train_model(x_train, y_train, params.n_estimators, params.random_state)
        metrics = evaluate_model(model, x_test, y_test)
        save_model(model, scaler, encoder, features, MODEL_PATH)
        state["artifact"] = load_model(MODEL_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur de réentraînement : {exc}") from exc

    return {
        "message": "Modèle réentraîné et rechargé",
        "n_estimators": params.n_estimators,
        "accuracy": round(metrics["accuracy"], 4),
    }
