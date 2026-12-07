import argparse
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

import mlflow
from mlflow.entities import ViewType
from mlflow.tracking._tracking_service.utils import _get_store

from utils.mlflow_utils import BASE_PATH, MLFlowUtils


def local_artifact_path(location: str, expected_suffix: tuple[str, ...]) -> Path:
    uri = urlsplit(location)
    path = Path(unquote(uri.path))
    artifact_root = Path(BASE_PATH).resolve() / "artifact"
    if (
        uri.scheme != "file"
        or uri.netloc
        or uri.query
        or uri.fragment
        or not path.is_relative_to(artifact_root)
        or path.parts[-len(expected_suffix):] != expected_suffix
        or path.resolve() != path
    ):
        raise SystemExit(f"Unsafe or unsupported artifact path: {location}")
    return path


def purge_model_artifacts(
    tracking_db: Path, experiment_id: str, run_ids: set[str], purge_records: bool = False
) -> None:
    with closing(sqlite3.connect(f"{tracking_db.resolve().as_uri()}?mode=ro", uri=True)) as db:
        models = db.execute(
            """
            SELECT m.model_id, m.source_run_id, m.artifact_location, r.run_uuid IS NULL
            FROM logged_models AS m
            LEFT JOIN runs AS r ON r.run_uuid = m.source_run_id
            WHERE m.experiment_id = ? AND m.name = 'CTAN'
              AND m.lifecycle_stage = 'deleted' AND m.source_run_id IS NOT NULL
            """,
            (experiment_id,),
        ).fetchall()

    paths = []
    for model_id, source_run_id, location, source_run_missing in models:
        if source_run_id not in run_ids and not (purge_records and source_run_missing):
            continue
        if not re.fullmatch(r"m-[0-9a-f]{32}", model_id):
            raise SystemExit(f"Unexpected model ID: {model_id}")
        path = local_artifact_path(location, ("models", model_id, "artifacts"))
        paths.append((model_id, path))

    store = _get_store(mlflow.get_tracking_uri()) if purge_records else None
    removed = 0
    for model_id, path in paths:
        if path.exists():
            shutil.rmtree(path)
            print(f"Removed artifacts for {model_id}: {path}")
            removed += 1
        if purge_records and path.parent.is_dir() and not any(path.parent.iterdir()):
            path.parent.rmdir()
        if store is not None:
            store._hard_delete_logged_model(model_id)
            print(f"Permanently deleted model {model_id}.")
    print(f"Removed {removed} model artifact directories.")


def purge_deleted_runs(run_artifacts: list[tuple[str, Path]]) -> None:
    store = _get_store(mlflow.get_tracking_uri())
    for run_id, path in run_artifacts:
        if store.get_run(run_id).info.lifecycle_stage != "deleted":
            raise SystemExit(f"Run is no longer deleted: {run_id}")
        if path.exists():
            shutil.rmtree(path)
        # Use the same run metadata cleanup as MLflow's gc command.
        store._hard_delete_run(run_id)
        print(f"Permanently deleted run {run_id}.")


def main(
    experiment_name: str,
    purge_artifacts: bool = False,
    purge_runs: bool = False,
) -> None:
    tracking_db = Path(BASE_PATH) / "tracking" / "experiments.db"
    if not tracking_db.is_file():
        raise SystemExit(f"MLflow tracking database not found: {tracking_db.resolve()}")

    MLFlowUtils.set_db()
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise SystemExit(f"MLflow experiment not found: {experiment_name}")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="params.model_name = 'CTAN'",
        run_view_type=ViewType.DELETED_ONLY,
        order_by=["start_time DESC"],
        output_format="list",
    )
    run_ids = [run.info.run_id for run in runs]
    if not run_ids:
        print(f"No deleted CTAN runs found in {experiment_name}.")
        if purge_runs:
            purge_model_artifacts(tracking_db, experiment.experiment_id, set(), purge_records=True)
        return

    run_artifacts = []
    if purge_runs:
        for run in runs:
            run_id = run.info.run_id
            if not re.fullmatch(r"[0-9a-f]{32}", run_id):
                raise SystemExit(f"Unexpected run ID: {run_id}")
            path = local_artifact_path(run.info.artifact_uri, (run_id, "artifacts"))
            run_artifacts.append((run_id, path))

    model_ids = []
    for run_id in run_ids:
        run_model_ids = MLFlowUtils.search_model_ids(
            experiment_name=experiment_name,
            run_id=run_id,
        )
        model_ids.extend(run_model_ids)
        for model_id in run_model_ids:
            print(f"run_id={run_id} model_id={model_id}")

    if model_ids:
        MLFlowUtils.remove_model(model_ids=model_ids)
    elif not (purge_artifacts or purge_runs):
        print(f"No CTAN models found for deleted runs in {experiment_name}.")

    if purge_artifacts or purge_runs:
        purge_model_artifacts(
            tracking_db, experiment.experiment_id, set(run_ids), purge_records=purge_runs
        )
    if purge_runs:
        purge_deleted_runs(run_artifacts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Delete CTAN models from deleted runs.")
    parser.add_argument("--experiment_name", default="TR-NE")
    parser.add_argument(
        "--purge-artifacts",
        action="store_true",
        help="Permanently remove local artifact files for deleted CTAN models.",
    )
    parser.add_argument(
        "--purge-runs",
        action="store_true",
        help="Permanently remove deleted CTAN runs, their models, and local artifacts.",
    )
    args = parser.parse_args()
    main(args.experiment_name, purge_artifacts=args.purge_artifacts, purge_runs=args.purge_runs)
