#!/bin/bash

# Script to run the FL server

cd "$(dirname "$0")/.."

echo "Starting FL Server..."
python -m flwr.server.start_server \
    --server-address 0.0.0.0:8080 \
    --num-rounds 10

