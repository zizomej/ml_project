# Image de base légère avec la même version de Python que le venv
FROM python:3.12-slim

LABEL description="API FastAPI de prédiction du churn client (MLOps - ESPRIT)"

# Pas de fichiers .pyc, logs affichés directement, pas de cache pip
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 1) Dépendances d'abord : cette couche est mise en cache tant que
#    requirements-docker.txt ne change pas (builds suivants plus rapides)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 2) Code de l'API et artefacts du modèle (uniquement le nécessaire)
COPY model_pipeline.py app.py ./
COPY classifier.joblib Churn_Modelling.csv ./

# 3) Sécurité : exécuter l'API avec un utilisateur non-root
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Vérification automatique de l'état de l'API
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# Lancer le web service FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
