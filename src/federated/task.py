"""yolo-app: A Flower / PyTorch app."""
from collections import OrderedDict
import yaml
import os
import copy
from pathlib import Path

import numpy as np
import torch
import tomli


toml_path = Path(__file__).parent.parent / "pyproject.toml"
with toml_path.open("rb") as f:
    toml_config = tomli.load(f)
DATASETS_PATH = toml_config["tool"]["flwr"]["app"]["config"]["datasets-path"]
PROJECT_PATH = toml_config["tool"]["flwr"]["app"]["config"]["project-path"]

def get_dataset_len(yaml_path, entry, dataset_id):
    """
    Return the number of images in a specific dataset, in the training, validation or test stack.

    Parameters:
        yaml_path(str): path to the yaml file that contains dataset path
        entry(str): indicates which stack we will count
    """
    global DATASETS_PATH
    with open(yaml_path, 'r') as file:
        entry_path = yaml.safe_load(file).get(entry)
    absolute_entry_path = f"{DATASETS_PATH}/pcb-defect-dataset_{dataset_id}/" + entry_path#.removeprefix("..")
    return len([f for f in os.listdir(absolute_entry_path) if os.path.isfile(os.path.join(absolute_entry_path, f))])


def get_weights(yolo_model):
    """
    Recieve a yolo model and returns the weights with ndarray format
    """
    return [val.cpu().numpy() for _, val in yolo_model.model.state_dict().items()]


def set_model(generic_model, parameters):
    """
    Returns a model which have the architecture of "generic_model" but the weights that are stored on "parameters" 
    """
    generic_model_copy = copy.deepcopy(generic_model)
    generic_model_state_dict = generic_model_copy.model.state_dict()
    new_state_dict = OrderedDict({k: torch.tensor(v) for k, v in zip(generic_model_state_dict.keys(), parameters)})
    generic_model_copy.model.load_state_dict(new_state_dict, strict=True)
    return generic_model_copy


def make_serializable(o):
    """
    Make a distionary serializable by json library
    """
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.float64, np.float32, np.int64, np.int32)):
        return o.item()
    return o
