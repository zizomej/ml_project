"""Supprimer les runs en retard (Late) accumulés pendant que le worker était arrêté."""

import asyncio

from prefect.client.orchestration import get_client
from prefect.client.schemas.filters import (
    FlowRunFilter,
    FlowRunFilterState,
    FlowRunFilterStateName,
)


async def main():
    async with get_client() as client:
        runs = await client.read_flow_runs(
            flow_run_filter=FlowRunFilter(
                state=FlowRunFilterState(name=FlowRunFilterStateName(any_=["Late"]))
            )
        )
        for run in runs:
            await client.delete_flow_run(run.id)
            print("supprimé :", run.name)
        print(len(runs), "run(s) en retard supprimé(s)")


asyncio.run(main())
