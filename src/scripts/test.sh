#!/bin/bash

cd ../

LOG_PATH="logs"
mkdir -p "$LOG_PATH"

python test.py --config ./configs/test.yaml >> "$LOG_PATH/test.log"

# python test.py --config ./configs/test_large.yaml >> "$LOG_PATH/test_large.log"
