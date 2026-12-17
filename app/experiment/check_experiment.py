import argparse
import mlflow
from torch.utils.data import DataLoader
from model import *
from model_train import *
from utils import *
from .config_info import *

def main(**kwargs):
    """
    0. Init Setting
    """
    ### unpack kwargs
    app_num=kwargs["app_num"]
    experiment_name=kwargs["experiment_name"]
    model_name=kwargs["model_name"]
    seed=kwargs["seed"]
    lr=kwargs["lr"]
    neural_execution=kwargs["neural_execution"]

    ### set mlflow db
    MLFlowUtils.set_db()
    
    match app_num:
        case 1:
            """
            check run_id
            """
            run_ids=MLFlowUtils.search_run_ids(
                experiment_name=experiment_name,
                model_name=model_name,
                seed=seed,
                lr=lr,
                neural_execution=neural_execution
            )
            for run_id in run_ids:
                print(run_id)

        case 2:
            """
            check model_ids
            """
            run_ids=MLFlowUtils.search_run_ids(
                experiment_name=experiment_name,
                model_name=model_name,
                seed=seed,
                lr=lr,
                neural_execution=neural_execution
            )
            model_ids=MLFlowUtils.search_model_ids(
                experiment_name=experiment_name,
                model_name=model_name,
                run_id=run_ids[0] # 가장 최근 run
            )
            for model_id in model_ids:
                print(model_id)

        case 3:
            """
            remove run
            """
            run_ids=MLFlowUtils.search_run_ids(
                experiment_name=experiment_name,
                model_name=model_name,
                seed=seed,
                lr=lr,
                neural_execution=neural_execution
            )
            MLFlowUtils.remove_run(run_ids=run_ids)

        case 4:
            """
            remove model
            """
            run_ids=MLFlowUtils.search_run_ids(
                experiment_name=experiment_name,
                model_name=model_name,
                seed=seed,
                lr=lr,
                neural_execution=neural_execution
            )
            model_ids=MLFlowUtils.search_model_ids(
                experiment_name=experiment_name,
                model_name=model_name,
                run_id=run_ids[0] # 가장 최근 run
            )
            MLFlowUtils.remove_model(model_ids=model_ids)

if __name__=="__main__":
    """
    Execute app
    """
    parser=argparse.ArgumentParser()
    parser.add_argument("--app_num",type=int,default=1)
    parser.add_argument("--experiment_name",type=str,default=f"TR-NE")
    parser.add_argument("--model_name",type=str,choices=list(MODEL_REGISTRY),default=f"TGAT")
    parser.add_argument("--seed",type=int,choices=[1,2,3],default=1)
    parser.add_argument("--lr",type=float,choices=[0.0001,0.0005],default=0.0001)
    parser.add_argument("--neural_execution",type=int,choices=[0,1],default=0)

    args=parser.parse_args()
    main(**vars(args))