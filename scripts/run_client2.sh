#!/bin/bash

# Script to run FL client 2

cd "$(dirname "$0")/.."

echo "Starting FL Client 2..."
python -m backend.fl.client_main \
    --cid client2 \
    --data-file client2_data.json \
    --model-type distilbert \
    --server-address localhost:8080

