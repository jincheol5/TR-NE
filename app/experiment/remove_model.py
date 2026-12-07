import argparse
from pathlib import Path

import mlflow
from mlflow.entities import ViewType

from utils.mlflow_utils import BASE_PATH, MLFlowUtils


def main(experiment_name: str) -> None:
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
        return

    model_ids = []
    for run_id in run_ids:
        run_model_ids = MLFlowUtils.search_model_ids(
            experiment_name=experiment_name,
            run_id=run_id,
        )
        model_ids.extend(run_model_ids)
        for model_id in run_model_ids:
            print(f"run_id={run_id} model_id={model_id}")

    if not model_ids:
        print(f"No CTAN models found for deleted runs in {experiment_name}.")
        return

    MLFlowUtils.remove_model(model_ids=model_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Delete CTAN models from deleted runs.")
    parser.add_argument("--experiment_name", default="TR-NE")
    args = parser.parse_args()
    main(args.experiment_name)
