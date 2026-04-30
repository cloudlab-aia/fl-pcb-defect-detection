# Federated Learning for PCB Defect Detection

This repository contains the implementation of a federated learning framework for PCB defect detection using YOLO-based models.

## Overview

Automatic defect detection in printed circuit boards (PCBs) is a key task in industrial quality control. Traditional approaches rely on centralized datasets, which are often not feasible due to privacy, ownership, and infrastructure constraints.

This project explores the use of **Federated Learning (FL)** as an alternative, enabling collaborative model training without sharing raw data.

## Experimental Setup

Three training schemes are evaluated:

- **Centralized training** (baseline)
- **Federated training (FedAvg)**
- **Local isolated training**

All experiments are conducted using the same dataset and evaluation protocol.

## Dataset

The experiments are based on the **PCB Defect Dataset**, which includes annotated images for six defect classes:

- mouse_bite
- spur
- missing_hole
- short
- open_circuit
- spurious_copper

## Model

- YOLO-based object detection model (Ultralytics)
- Same configuration across all experiments for fair comparison

## Metrics

Performance is evaluated using:

- Precision
- Recall
- F1-score
- mAP50
- mAP50-95

## Results

The results show that:

- Centralized training achieves the highest performance
- Federated learning provides competitive results without data centralization
- Federated models outperform isolated local training
