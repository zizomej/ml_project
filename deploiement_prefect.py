"""
deploiement_prefect.py
======================
Atelier 3 - Étape 05 : planification des flows avec Prefect.

    - all      : tous les jours à 02:00 (heure de Tunis)
    - evaluate : tous les jours à 08:00
    - train    : à la demande
    - code     : à la demande
"""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import flow_all, flow_code, flow_evaluate, flow_train

TIMEZONE = "Africa/Tunis"

if __name__ == "__main__":
    serve(
        flow_all.to_deployment(
            name="ml-pipeline-all",
            schedules=[CronSchedule(cron="0 2 * * *", timezone=TIMEZONE)],
            tags=["mlops", "full-pipeline"],
        ),
        flow_evaluate.to_deployment(
            name="ml-pipeline-evaluate",
            schedules=[CronSchedule(cron="0 8 * * *", timezone=TIMEZONE)],
            tags=["mlops", "monitoring"],
        ),
        flow_train.to_deployment(name="ml-pipeline-train", tags=["mlops", "training"]),
        flow_code.to_deployment(name="ml-pipeline-code", tags=["mlops", "ci"]),
    )
