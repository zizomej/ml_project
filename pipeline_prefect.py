"""
pipeline_prefect.py
===================
Ateliers 3 et 4 - Pipeline Prefect (MLOps, ESPRIT)

Lancement :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (alias : entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow api          (Atelier 4 : lance FastAPI)

Optimisations :
    - formatage / qualité / sécurité ciblent UNIQUEMENT les fichiers du projet ;
    - qualité (flake8) et sécurité (bandit) s'exécutent en parallèle ;
    - install-dependencies en cache (relancé seulement si requirements.txt change) ;
    - prepare-data en cache (relancé seulement si le CSV ou model_pipeline.py change) ;
    - les tasks appellent directement les fonctions de main.py ;
    - retries sur les tasks réseau (git, pip) ;
    - le flow échoue si l'accuracy < seuil ;
    - start-api ne relance pas l'API si elle tourne déjà.
"""

import argparse
import hashlib

# Bandit : subprocess utilisé avec des commandes fixes, sans shell
import subprocess  # nosec B404
import sys
import time
import urllib.request
from datetime import timedelta
from pathlib import Path

from prefect import flow, get_run_logger, task

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from main import (  # noqa: E402
    run_evaluate,
    run_load,
    run_predict,
    run_prepare,
    run_save,
    run_train,
)

PYTHON = sys.executable  # le python du venv actif
DATA_PATH = str(PROJECT_DIR / "Churn_Modelling.csv")
MODEL_PATH = str(PROJECT_DIR / "classifier.joblib")
REQUIREMENTS = PROJECT_DIR / "requirements.txt"

# Optimisation : seuls les fichiers du projet sont analysés
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
TEST_DIR = "tests"
MIN_ACCURACY = 0.80

# Atelier 4 : API FastAPI
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = 8000
API_URL = f"http://127.0.0.1:{API_PORT}"


# --------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------
def _run(cmd):
    """Exécuter une commande dans le dossier du projet et logger sa sortie."""
    logger = get_run_logger()
    logger.info("$ %s", " ".join(cmd))
    result = subprocess.run(  # nosec B603
        cmd, cwd=PROJECT_DIR, capture_output=True, text=True, check=False
    )
    if result.stdout.strip():
        logger.info(result.stdout.strip())
    if result.stderr.strip():
        logger.info(result.stderr.strip())
    if result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")
    return result.stdout


def _file_hash(*paths):
    """Empreinte MD5 du contenu d'un ou plusieurs fichiers (clé de cache)."""
    digest = hashlib.md5(usedforsecurity=False)
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _deps_cache_key(context, parameters):
    """Le cache de pip est invalidé dès que requirements.txt change."""
    return "deps-" + _file_hash(REQUIREMENTS)


def _data_cache_key(context, parameters):
    """Le cache des données est invalidé si le CSV ou le prétraitement change."""
    return "data-" + _file_hash(parameters["data_path"], PROJECT_DIR / "model_pipeline.py")


def _api_is_up():
    """Renvoyer True si l'API répond sur /health."""
    try:
        with urllib.request.urlopen(f"{API_URL}/health", timeout=2) as resp:  # nosec B310
            return resp.status == 200
    except OSError:
        return False


# --------------------------------------------------------------------------
# Tasks : récupération du projet et dépendances
# --------------------------------------------------------------------------
@task(name="git-pull", retries=2, retry_delay_seconds=5)
def git_pull():
    """Récupérer la dernière version du projet depuis le dépôt Git distant."""
    logger = get_run_logger()
    if not (PROJECT_DIR / ".git").exists():
        logger.warning("Pas de dépôt Git dans %s : étape ignorée.", PROJECT_DIR)
        return
    _run(["git", "pull", "--ff-only"])


@task(
    name="install-dependencies",
    retries=2,
    retry_delay_seconds=10,
    cache_key_fn=_deps_cache_key,
    cache_expiration=timedelta(days=7),
)
def install_dependencies():
    """Installer les dépendances (relancé uniquement si requirements.txt change)."""
    _run([PYTHON, "-m", "pip", "install", "-q", "-r", str(REQUIREMENTS)])


# --------------------------------------------------------------------------
# Tasks : suivi du code
# --------------------------------------------------------------------------
@task(name="format-code")
def format_code():
    """Formater le code avec black (fichiers du projet uniquement)."""
    _run([PYTHON, "-m", "black", "--line-length", "100", *CODE_FILES, TEST_DIR])


@task(name="code-quality")
def code_quality():
    """Vérifier la qualité du code avec flake8 (fichiers du projet uniquement)."""
    _run([PYTHON, "-m", "flake8", "--max-line-length=100", *CODE_FILES])


@task(name="code-security")
def code_security():
    """Analyser la sécurité avec bandit (sévérité moyenne et haute)."""
    _run([PYTHON, "-m", "bandit", "-q", "-ll", *CODE_FILES])


@task(name="unit-tests")
def unit_tests():
    """Exécuter les tests unitaires avec pytest."""
    _run([PYTHON, "-m", "pytest", "-q", TEST_DIR])


# --------------------------------------------------------------------------
# Tasks : données, modèle et API (appellent les fonctions de main.py)
# --------------------------------------------------------------------------
@task(name="prepare-data", cache_key_fn=_data_cache_key, cache_expiration=timedelta(days=1))
def prepare_data_task(data_path=DATA_PATH):
    """Charger et prétraiter les données."""
    return run_prepare(data_path)


@task(name="train-model")
def train_model_task(data):
    """Entraîner le modèle."""
    return run_train(data)


@task(name="save-model")
def save_model_task(model, data, model_path=MODEL_PATH):
    """Sauvegarder le modèle entraîné."""
    return run_save(model, data, model_path)


@task(name="load-model")
def load_model_task(model_path=MODEL_PATH):
    """Charger le modèle sauvegardé."""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"{model_path} introuvable : lancez d'abord le flow 'train'.")
    return run_load(model_path)


@task(name="evaluate-model")
def evaluate_model_task(artifact, data, min_accuracy=MIN_ACCURACY):
    """Évaluer le modèle et vérifier qu'il atteint le seuil d'accuracy."""
    metrics = run_evaluate(artifact, data)
    accuracy = metrics["accuracy"]
    if accuracy < min_accuracy:
        raise ValueError(f"Accuracy {accuracy:.2%} < seuil {min_accuracy:.0%}")
    get_run_logger().info(
        "Accuracy %.2f %% (seuil %.0f %% respecté)", accuracy * 100, min_accuracy * 100
    )
    return accuracy


@task(name="predict")
def predict_task(artifact):
    """Prédire pour le client exemple."""
    return run_predict(artifact)


@task(name="start-api")
def start_api():
    """Démarrer l'API FastAPI (uvicorn) en arrière-plan et attendre qu'elle réponde."""
    logger = get_run_logger()
    if _api_is_up():
        logger.info("API déjà démarrée : %s/docs", API_URL)
        return API_URL
    cmd = [PYTHON, "-m", "uvicorn", "app:app", "--host", API_HOST, "--port", str(API_PORT)]
    logger.info("$ %s", " ".join(cmd))
    with open(PROJECT_DIR / "uvicorn.log", "a", encoding="utf-8") as log_file:
        subprocess.Popen(  # nosec B603
            cmd, cwd=PROJECT_DIR, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True
        )
    for _ in range(30):
        if _api_is_up():
            logger.info("API démarrée : %s/docs (logs : uvicorn.log)", API_URL)
            return API_URL
        time.sleep(1)
    raise RuntimeError("L'API n'a pas démarré en 30 s : voir uvicorn.log")


# --------------------------------------------------------------------------
# Flows
# --------------------------------------------------------------------------
@flow(name="code", log_prints=True)
def flow_code():
    """Formatage -> (qualité || sécurité) -> tests unitaires."""
    install_dependencies()
    format_code()
    # Optimisation : qualité et sécurité sont indépendantes -> en parallèle
    quality = code_quality.submit()
    security = code_security.submit()
    quality.result()
    security.result()
    unit_tests()


@flow(name="train", log_prints=True)
def flow_train(data_path=DATA_PATH, model_path=MODEL_PATH):
    """Préparation des données -> entraînement -> sauvegarde."""
    data = prepare_data_task(data_path)
    model = train_model_task(data)
    save_model_task(model, data, model_path)
    log_mlflow_task(model, data, model_path)


@flow(name="evaluate", log_prints=True)
def flow_evaluate(data_path=DATA_PATH, model_path=MODEL_PATH):
    """Chargement du modèle -> évaluation."""
    data = prepare_data_task(data_path)  # instantané grâce au cache
    artifact = load_model_task(model_path)
    return evaluate_model_task(artifact, data)


@flow(name="predict", log_prints=True)
def flow_predict(model_path=MODEL_PATH):
    """Chargement du modèle -> prédiction pour le client exemple."""
    return predict_task(load_model_task(model_path))


@flow(name="all", log_prints=True)
def flow_all(data_path=DATA_PATH, model_path=MODEL_PATH):
    """Pipeline complet : git -> dépendances -> code -> données -> modèle."""
    git_pull()
    flow_code()  # formatage, qualité, sécurité, tests (avant les données)
    data = prepare_data_task(data_path)
    model = train_model_task(data)
    save_model_task(model, data, model_path)
    log_mlflow_task(model, data, model_path)
    artifact = load_model_task(model_path)
    evaluate_model_task(artifact, data)
    predict_task(artifact)


@flow(name="api", log_prints=True)
def flow_api(model_path=MODEL_PATH):
    """Vérifier que le modèle existe -> lancer l'API FastAPI."""
    load_model_task(model_path)
    return start_api()


# --------------------------------------------------------------------------
# Atelier 6 : Docker (CD) - construction, publication et lancement de l'image
# --------------------------------------------------------------------------
DOCKER_USER = "azizdocker2026"
DOCKER_IMAGE = "medaziz_mejri_4ds4_mlops"
DOCKER_REPO = f"{DOCKER_USER}/{DOCKER_IMAGE}"
CONTAINER_NAME = "churn-api"


def _image_tag():
    """Tag de version = hash court du commit Git (sinon 'v1')."""
    result = subprocess.run(  # nosec B603 B607
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "v1"


@task(name="docker-build")
def docker_build():
    """Construire l'image Docker avec un tag de version et le tag latest."""
    tag = _image_tag()
    _run(
        [
            "docker",
            "build",
            "-t",
            DOCKER_IMAGE,
            "-t",
            f"{DOCKER_REPO}:{tag}",
            "-t",
            f"{DOCKER_REPO}:latest",
            ".",
        ]
    )
    return tag


@task(name="docker-push", retries=3, retry_delay_seconds=30)
def docker_push(tag):
    """Publier l'image sur Docker Hub (retries : connexion lente)."""
    _run(["docker", "push", f"{DOCKER_REPO}:{tag}"])
    _run(["docker", "push", f"{DOCKER_REPO}:latest"])
    return f"https://hub.docker.com/r/{DOCKER_REPO}/tags"


@task(name="docker-run")
def docker_run(tag):
    """(Re)lancer le conteneur de l'API et attendre qu'il réponde."""
    logger = get_run_logger()
    # Supprimer l'ancien conteneur s'il existe (pas d'erreur s'il n'existe pas)
    subprocess.run(  # nosec B603 B607
        ["docker", "rm", "-f", CONTAINER_NAME], capture_output=True, check=False
    )
    _run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "-p",
            f"{API_PORT}:8000",
            f"{DOCKER_REPO}:{tag}",
        ]
    )
    for _ in range(30):
        if _api_is_up():
            logger.info("Conteneur %s prêt : %s/docs", CONTAINER_NAME, API_URL)
            return API_URL
        time.sleep(1)
    raise RuntimeError(f"Le conteneur ne répond pas : docker logs {CONTAINER_NAME}")


@flow(name="cd", log_prints=True)
def flow_cd(push=True):
    """CD : tests -> build de l'image -> push Docker Hub -> lancement du conteneur."""
    unit_tests()  # on ne publie jamais une image dont les tests échouent
    tag = docker_build()
    if push:
        docker_push(tag)
    return docker_run(tag)


# --------------------------------------------------------------------------
# Atelier 5 : MLflow (suivi des expériences + interface automatisée)
# --------------------------------------------------------------------------
MLFLOW_PORT = 5000
MLFLOW_URL = f"http://127.0.0.1:{MLFLOW_PORT}"


def _mlflow_is_up():
    """Vérifier que l'interface MLflow répond sur /health."""
    import urllib.request

    try:
        with urllib.request.urlopen(f"{MLFLOW_URL}/health", timeout=2) as resp:  # nosec B310
            return resp.status == 200
    except OSError:
        return False


@task(name="log-mlflow")
def log_mlflow_task(model, data, model_path=MODEL_PATH):
    """Enregistrer paramètres, métriques, artefact et modèle dans MLflow."""
    from model_pipeline import log_mlflow_run

    logger = get_run_logger()
    if not _mlflow_is_up():
        logger.warning("MLflow UI arrêtée : lancez 'python pipeline_prefect.py --flow mlflow'")
        return None
    x_test, y_test = data["x_test"], data["y_test"]
    params = {
        "model": type(model).__name__,
        "n_estimators": model.n_estimators,
        "random_state": model.random_state,
        "n_features": x_test.shape[1],
    }
    run_id, metrics = log_mlflow_run(
        model,
        x_test,
        y_test,
        params,
        artifacts=[model_path],
        run_name=f"rf-{model.n_estimators}",
    )
    logger.info("Run MLflow %s : accuracy %.4f", run_id, metrics["accuracy"])
    return run_id


@task(name="start-mlflow-ui")
def start_mlflow_ui():
    """Démarrer l'interface MLflow (backend SQLite) si elle n'est pas déjà lancée."""
    import time

    logger = get_run_logger()
    if _mlflow_is_up():
        logger.info("MLflow UI déjà démarrée : %s", MLFLOW_URL)
        return MLFLOW_URL
    mlflow_bin = str(Path(PYTHON).parent / "mlflow")
    cmd = [
        mlflow_bin,
        "ui",
        "--backend-store-uri",
        "sqlite:///mlflow.db",
        "--host",
        API_HOST,
        "--port",
        str(MLFLOW_PORT),
    ]
    with open(PROJECT_DIR / "mlflow.log", "a") as log:
        subprocess.Popen(  # nosec B603
            cmd, cwd=PROJECT_DIR, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    for _ in range(90):
        if _mlflow_is_up():
            logger.info("MLflow UI démarrée : %s", MLFLOW_URL)
            return MLFLOW_URL
        time.sleep(1)
    raise RuntimeError("MLflow UI n'a pas démarré (voir mlflow.log)")


@flow(name="mlflow", log_prints=True)
def flow_mlflow():
    """Commande automatisée : lancer l'interface MLflow."""
    url = start_mlflow_ui()
    print(f"Interface MLflow : {url}")
    return url


FLOWS = {
    "mlflow": flow_mlflow,
    "all": flow_all,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "api": flow_api,
    "cd": flow_cd,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Customer Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all", help="flow à exécuter")
    FLOWS[parser.parse_args().flow]()
