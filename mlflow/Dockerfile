# Serveur MLflow : suivi des métriques et stockage des modèles
FROM python:3.12-slim

LABEL description="Serveur MLflow - Customer Churn (MLOps - ESPRIT)"

# Même version que le client installé dans le venv
ARG MLFLOW_VERSION=3.18.0

# Connexion instable : délai plus long, plus de tentatives,
# et reprise des téléchargements interrompus (pip >= 25.1)
ENV PIP_NO_CACHE_DIR=1 \
    PIP_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PIP_RESUME_RETRIES=20 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

# pip récent : il sait reprendre un téléchargement coupé au lieu de le corrompre
RUN pip install --no-cache-dir --upgrade pip

# Une couche par gros paquet : si une étape échoue, les précédentes restent en cache
RUN pip install --no-cache-dir numpy
RUN pip install --no-cache-dir scipy
RUN pip install --no-cache-dir pandas scikit-learn
RUN pip install --no-cache-dir pyarrow
RUN pip install --no-cache-dir matplotlib
RUN pip install --no-cache-dir "mlflow==${MLFLOW_VERSION}"

# Sécurité : utilisateur non-root, données dans /mlflow (monté en volume)
RUN useradd --create-home mlflowuser && mkdir -p /mlflow && chown mlflowuser /mlflow
USER mlflowuser
WORKDIR /mlflow

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health')"

# Métriques/paramètres dans SQLite, modèles dans /mlflow/artifacts
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--workers", "2", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts"]
