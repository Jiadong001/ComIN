#!/bin/bash

cd ../

LOG_PATH="logs"
mkdir -p "$LOG_PATH"

python train.py --config ./configs/train.yaml > "$LOG_PATH/train.log"

# python train.py --config ./configs/train_large.yaml > "$LOG_PATH/train_large.log"
