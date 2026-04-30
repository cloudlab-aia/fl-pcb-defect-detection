"""yolo-app: A Flower / PyTorch app."""
import json
import statistics

from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from ultralytics import YOLO

from yolo_app.task import get_weights, set_model, make_serializable
from .my_strategy import CustomFedAvg


def get_evaluate_fn(yaml_files_path):
    """
    This function is used to evaluate the global model weights on each round, after local weights aggregation.
    """
    def evaluate(server_round, parameter_ndarrays, config):
        """
        Global model evaluation function

        Returns:
            tuple:
                float: loss but is not important on YOLO training
                dict: {"metrics": json.dumps({"metrics/precision(B)": float, "metrics/recall(B)": float, "metrics/mAP50(B)": float, "metrics/mAP50-95(B)": float, "fitness": float, 
                        "p_class": ['black-bishop', 'black-king', 'black-knight', 'black-pawn', 'black-queen', 'black-rook', 'white-bishop', 'white-king', 'white-knight', 'white-pawn', 'white-queen', 'white-rook'], 
                        "r_class": ['black-bishop', 'black-king', 'black-knight', 'black-pawn', 'black-queen', 'black-rook', 'white-bishop', 'white-king', 'white-knight', 'white-pawn', 'white-queen', 'white-rook'], 
                        "map5095_class": [all, 'black-bishop', 'black-king', 'black-knight', 'black-pawn', 'black-queen', 'black-rook', 'white-bishop', 'white-king', 'white-knight', 'white-pawn', 'white-queen', 'white-rook']})}
        """
        generic_model = YOLO("/workspace/src/federated_learning/yolo-app/yolo11s_generic_model.pt")
        try:
            model = set_model(generic_model, parameter_ndarrays) # Build model
        except:
            return 0.0, {"metrics": ""} # On first round we bypass global evaluation, parameters are void
        model.to('cpu') # CPU to avoid gpu overload
        
        validation_results = model.val(data=f"{yaml_files_path}/global_data.yaml", workers=0)
        mean_metrics = validation_results.results_dict
        mean_metrics["p_class"] = validation_results.box.p
        mean_metrics["r_class"] = validation_results.box.r
        mean_metrics["map5095_class"] = validation_results.box.maps
        mean_metrics["f1_class"] = validation_results.box.f1
        mean_metrics["f1"] = statistics.fmean(validation_results.box.f1)
        return 0.0, {"metrics": json.dumps(mean_metrics, default=make_serializable)}
    return evaluate


def server_fn(context: Context):
    # Read from config
    num_rounds = context.run_config["num-server-rounds"]
    fraction_fit = context.run_config["fraction-fit"]
    yolo_architecture = context.run_config["yolo-architecture"]
    yaml_files_path = context.run_config["yaml-files-path"]

    # Initialize model parameters
    initial_model = YOLO(yolo_architecture)
    ndarrays = get_weights(initial_model)
    parameters = ndarrays_to_parameters(ndarrays)

    # Define strategy
    strategy = CustomFedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=1.0,
        min_available_clients=2,
        initial_parameters=parameters,
        evaluate_fn=get_evaluate_fn(yaml_files_path)
    )
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)


# Create ServerApp
app = ServerApp(server_fn=server_fn)
