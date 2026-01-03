#!/bin/bash

set -Eeuxa pipefail
python3 ./convert_data.py
modal run runner.py --code-path ./src/main.cu