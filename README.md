# Federated Learning for PCB Defect Detection using YOLO

This repository contains the implementation of a distributed learning system for PCB defect detection based on Federated Learning and YOLO models.

## Motivation

In industrial environments, defect detection models often require large amounts of visual data. However, data centralization is not always feasible due to privacy, ownership, and infrastructure constraints.

This project explores Federated Learning as an alternative to centralized training.

## Experimental Setup

Three training strategies are evaluated:

* **Centralized training** (upper-bound performance)
* **Federated Learning (FedAvg)** using Flower
* **Local isolated training**

All models are evaluated on a common global test set.

## Project Structure

* `src/federated/` → Federated Learning implementation (Flower)
* `src/centralized/` → Centralized and local training scripts
* `configs/` → Dataset configuration files
* `weights/` → Model checkpoints (ignored)
* `outputs/` → Training results (ignored)

## Requirements

```
pip install -r requirements.txt
```

## Dataset

PCB Defect Dataset:
https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset
