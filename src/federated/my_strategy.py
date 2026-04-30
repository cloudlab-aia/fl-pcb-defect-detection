import json
from datetime import datetime

from flwr.server.strategy import FedAvg
from flwr.server.client_proxy import ClientProxy
from flwr.common import FitRes, Parameters, parameters_to_ndarrays
from ultralytics import YOLO
from torch.utils.tensorboard.writer import SummaryWriter
import torch

from .task import set_model, PROJECT_PATH


class CustomFedAvg(FedAvg):
    """
    Custom strategy from Federated Average strategy
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Name the data in tensorboard
        name = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
        log_dir = "runs/flower_" + name
        self.writer = SummaryWriter(log_dir=log_dir)

        self.results_to_save = {}

        self.class_names = ['bishop', 'black-bishop', 'black-king', 'black-knight', 'black-pawn', 'black-queen', 'black-rook', 'white-bishop', 'white-king', 'white-knight', 'white-pawn', 'white-queen', 'white-rook']

    def aggregate_fit(self,
                      server_round: int,
                      results: list[tuple[ClientProxy, FitRes]],
                      failures: list[tuple[ClientProxy, FitRes] | BaseException]
                      ) -> tuple[Parameters | None, dict[str, bool | bytes | float | int | str]]:
        """
        Save intermediate wrights of the global model
        """
        global PROJECT_PATH
        parameters_aggregated, metrics_aggregated = super().aggregate_fit(server_round, results, failures)

        # Load actual model state
        ndarrays_parameters = parameters_to_ndarrays(parameters_aggregated)
        generic_model = YOLO(f"{PROJECT_PATH}/yolo11s_generic_model.pt")
        model = set_model(generic_model, ndarrays_parameters)
        torch.save(model.model.state_dict(), f"{PROJECT_PATH}/global_model_weights/global_model_round_{server_round}.pt")
        
        return parameters_aggregated, metrics_aggregated
    
    def evaluate(self,
                 server_round: int,
                 parameters: Parameters
                 ) -> tuple[float, dict[str, bool | bytes | float | int | str]] | None:
        """
        Upload results to tensorboard

        Returns:
            tuple:
                float: loss but is not important on YOLO training
                dict: {"metrics": json.dumps({"metrics/precision(B)": float, "metrics/recall(B)": float, "metrics/mAP50(B)": float, "metrics/mAP50-95(B)": float, "fitness": float, 
                        "p_class": ['black-bishop', 'black-king', 'black-knight', 'black-pawn', 'black-queen', 'black-rook', 'white-bishop', 'white-king', 'white-knight', 'white-pawn', 'white-queen', 'white-rook'], 
                        "r_class": ['black-bishop', 'black-king', 'black-knight', 'black-pawn', 'black-queen', 'black-rook', 'white-bishop', 'white-king', 'white-knight', 'white-pawn', 'white-queen', 'white-rook'], 
                        "map5095_class": [all, 'black-bishop', 'black-king', 'black-knight', 'black-pawn', 'black-queen', 'black-rook', 'white-bishop', 'white-king', 'white-knight', 'white-pawn', 'white-queen', 'white-rook']})}
        """
        loss, metrics = super().evaluate(server_round, parameters)

        # JSON RESULTS
        my_results = {**metrics}
        self.results_to_save[server_round] = my_results
        with open("results.json", "w") as json_file:
            json.dump(self.results_to_save, json_file, indent=4)

        # Tensorboard
        if metrics["metrics"] != '':
            global_metrics = json.loads(metrics["metrics"])
            self.writer.add_scalar("MeanPrecision", global_metrics["metrics/precision(B)"], server_round)
            self.writer.add_scalar("MeanRecall", global_metrics["metrics/recall(B)"], server_round)
            self.writer.add_scalar("MeanMap50", global_metrics["metrics/mAP50(B)"], server_round)
            self.writer.add_scalar("MeanMap50-95", global_metrics["metrics/mAP50-95(B)"], server_round)
            self.writer.add_scalar("F1", global_metrics["f1"], server_round)
            for class_name, precision in zip(self.class_names[1:], global_metrics["p_class"]):
                self.writer.add_scalar(f"Precision/{class_name}", precision, server_round)
            for class_name, recall in zip(self.class_names[1:], global_metrics["r_class"]):
                self.writer.add_scalar(f"Recall/{class_name}", recall, server_round)
            for class_name, map5095 in zip(self.class_names[1:], global_metrics["map5095_class"][1:]):
                self.writer.add_scalar(f"Map50-95/{class_name}", map5095, server_round)
            for class_name, f1 in zip(self.class_names[1:], global_metrics["f1_class"]):
                self.writer.add_scalar(f"F1/{class_name}", f1, server_round)
                
        return loss, metrics
    