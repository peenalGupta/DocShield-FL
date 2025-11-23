#!/bin/bash

# Script to run FL client 1

cd "$(dirname "$0")/.."

echo "Starting FL Client 1..."
python -m backend.fl.client_main \
    --cid client1 \
    --data-file client1_data.json \
    --model-type distilbert \
    --server-address localhost:8080

