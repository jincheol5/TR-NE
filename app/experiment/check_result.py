import argparse
import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient


# Metric history does not include the test configuration. Match entries to
# the order of N_NODES in script/experiment/test_model.sh.
N_NODES = (20, 50, 100, 500, 1000)
METRICS = (
    "test_acc",
    "test_ap",
    "test_pos_recall",
    "test_neg_recall",
    "test_balanced_acc",
)
CONFIG_COLUMNS = ["model_name", "seed", "lr", "neural_execution"]
RUN_PARAMS = [f"params.{name}" for name in CONFIG_COLUMNS]
TRACKING_DB = Path("../data/TR-NE/tracking/experiments.db")


def main(experiment_name: str) -> None:
    if not TRACKING_DB.is_file():
        raise SystemExit(f"MLflow tracking database not found: {TRACKING_DB.resolve()}")

    mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB.as_posix()}")
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise SystemExit(f"MLflow experiment not found: {experiment_name}")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
    )
    if not set(RUN_PARAMS).issubset(runs.columns):
        raise SystemExit(f"No training runs with {', '.join(CONFIG_COLUMNS)} were found.")

    # test_model.py writes to the latest training run for each configuration.
    runs = runs.dropna(subset=RUN_PARAMS).drop_duplicates(subset=RUN_PARAMS)
    rows = []
    for run_id, *config_values in runs[["run_id", *RUN_PARAMS]].itertuples(index=False, name=None):
        config = dict(zip(CONFIG_COLUMNS, config_values))
        histories = {
            metric: sorted(
                client.get_metric_history(run_id, metric),
                key=lambda point: point.timestamp,
            )
            for metric in METRICS
        }
        if all(not history for history in histories.values()):
            continue
        if any(
            len(history) != len(N_NODES)
            or len({point.timestamp for point in history}) != len(N_NODES)
            for history in histories.values()
        ):
            print(
                f"Skipping run {run_id}: expected {len(N_NODES)} distinctly timed "
                "entries per test metric.",
                file=sys.stderr,
            )
            continue

        for index, n_node in enumerate(N_NODES):
            rows.append({
                **config,
                "n_node": n_node,
                **{metric: histories[metric][index].value for metric in METRICS},
            })

    if not rows:
        raise SystemExit("No complete test metric histories were found.")

    summary = (
        pd.DataFrame(rows)
        .groupby(["model_name", "neural_execution", "n_node"])[list(METRICS)]
        .agg(["mean", "std"])
    )
    for (neural_execution, model_name), group in summary.groupby(
        level=["neural_execution", "model_name"], sort=True
    ):
        print(f"model_name={model_name}, neural_execution={neural_execution}")
        print(
            group.droplevel(["model_name", "neural_execution"]).to_string(
                float_format=lambda value: f"{value:.4f}"
            )
        )
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Summarize test metrics across seeds and learning rates "
            "by model, neural execution, and node count."
        )
    )
    parser.add_argument("--experiment_name", default="TR-NE")
    main(experiment_name=parser.parse_args().experiment_name)
