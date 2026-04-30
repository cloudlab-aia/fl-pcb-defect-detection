"""yolo-app: A Flower / PyTorch app."""
import json

from flwr.client import ClientApp, NumPyClient
from flwr.common import Context, ConfigRecord
from ultralytics import YOLO
import torch

from yolo_app.task import get_weights, set_model, get_dataset_len, make_serializable


class FlowerClient(NumPyClient):
    def __init__(self, dataset_yaml_path, local_epochs, yolo_architecture, partition_id, context: Context):
        self.dataset_path = dataset_yaml_path
        self.local_epochs = local_epochs
        self.partition_id = partition_id
        self.initial_model = YOLO(yolo_architecture)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        #runs path
        self.runs_path = context.run_config["runs-path"]

        # Initialize context to know if it is the first time the model is used or not
        self.client_state = context.state
        if "client_info" not in self.client_state.config_records:
            self.client_state.config_records["client_info"] = ConfigRecord({"first_train": True, "last_train_save_dir": ""})

    def fit(self, parameters, config):
        client_info = self.client_state.config_records["client_info"] # Charge context

        # After the first round we have to use the generic model for 12 classes 
        if client_info["first_train"]:
            model = set_model(self.initial_model, parameters)
        else:
            last_train_save_dir = client_info["last_train_save_dir"]
            model = set_model(YOLO(f"{self.runs_path}/{last_train_save_dir}/weights/best.pt"), parameters) # We use as generic weights, those saved as best in the previous epoch

        results = model.train(data=self.dataset_path, epochs=self.local_epochs, imgsz=416, workers=0)

        # Update conext values
        client_info["first_train"] = False
        client_info["last_train_save_dir"] = str(results.save_dir)

        # Charge best model of training to return the parameters
        best_model = YOLO(f"{self.runs_path}/{results.save_dir}/weights/best.pt")
        dataset_len = get_dataset_len(self.dataset_path, "train", self.partition_id)

        return (
            get_weights(best_model),
            dataset_len,
            {},
        )

    def evaluate(self, parameters, config):
        client_info = self.client_state.config_records["client_info"] # Charge context
        last_train_save_dir = client_info["last_train_save_dir"]

        model = set_model(YOLO(f"{self.runs_path}/{last_train_save_dir}/weights/best.pt"), parameters) #We use as generic weights, those saved as best in the actual epoch
        metrics = model.val(workers=0)
        dataset_len = get_dataset_len(self.dataset_path, "val", self.partition_id)

        return 0.0, dataset_len, {"local_metrics": json.dumps(metrics.results_dict, default=make_serializable)}


def client_fn(context: Context):
    partition_id = context.node_config["partition-id"] # User entry when execute a client in a terminal
    yaml_files_path = context.run_config["yaml-files-path"]
    dataset_yaml_path = f"{yaml_files_path}/data{partition_id}.yaml" # Yaml with dataset info for YOLO

    local_epochs = context.run_config["local-epochs"]
    yolo_architecture = context.run_config["yolo-architecture"]

    # Return Client instance
    return FlowerClient(dataset_yaml_path, local_epochs, yolo_architecture, partition_id, context).to_client()


# Flower ClientApp
app = ClientApp(
    client_fn,
)
