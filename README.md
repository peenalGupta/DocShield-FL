# HackSecureDoc-FL

**Federated Document Classification with Central Differential Privacy and Secure Aggregation**

A production-ready federated learning system for privacy-preserving document classification, featuring central differential privacy (server-side), secure aggregation, and a web-based dashboard for experiment management and monitoring.

## Overview

HackSecureDoc-FL implements a federated learning pipeline for classifying documents into categories (invoice, contract, hr_document, other) while preserving privacy through:

- **Central Differential Privacy**: DP applied at the aggregator/server level
- **Secure Aggregation**: Abstraction layer for secure multi-party aggregation protocols
- **Federated Learning**: Using Flower framework for FL orchestration
- **Web Dashboard**: React-based UI for experiment configuration and real-time monitoring

## Architecture

```
┌─────────────────┐
│  Web Dashboard  │ (React + Vite + Tailwind)
│   (Port 3000)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  FastAPI Backend│ (Port 8000)
│  (Orchestration)│
└────────┬────────┘
         │
         ├──────────────┬──────────────┐
         ▼              ▼              ▼
    ┌────────┐    ┌────────┐    ┌────────┐
    │Client 1│    │Client 2│    │ FL     │
    │        │    │        │    │ Server │
    │        │    │        │    │(Port   │
    │        │    │        │    │ 8080)  │
    └────────┘    └────────┘    └────────┘
```

## Features

### Model Support
- **DistilBERT** (default): Transformer-based model with trainable classification head
- **TF-IDF + Logistic Regression**: Lightweight baseline model

### Privacy Features
- Central DP with configurable noise multiplier and clipping norm
- Privacy budget tracking (ε, δ) across FL rounds
- Secure aggregation abstraction (ready for cryptographic protocols)

### Dashboard Features
- Real-time metrics visualization (accuracy, loss, epsilon)
- Experiment configuration UI
- Confusion matrix display
- Round-by-round metrics table

## Prerequisites

- **Python**: 3.10 or 3.11 (avoid 3.13/3.14 due to protobuf/flwr compatibility)
- **Node.js**: 18+ (for frontend)
- **Ubuntu 22.04** (or compatible Linux distribution)
- **4 cores / 8 threads, 20 GB RAM, 500 GB SSD** (recommended)

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd DocShield-FL
```

### 2. Set Up Python Environment

```bash
# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Set Up Frontend

```bash
cd frontend
npm install
cd ..
```

### 4. Generate Synthetic Data

```bash
python -m backend.ml.data
```

This creates:
- `data/client1_data.json` - Training data for client 1
- `data/client2_data.json` - Training data for client 2
- `data/test_data.json` - Test set for evaluation

## Usage

### Option 1: Using Docker Compose (Recommended)

```bash
# Build and start all services
docker-compose up --build

# Access dashboard at http://localhost:3000
# API at http://localhost:8000
```

### Option 2: Manual Setup

#### Terminal 1: Start Backend API

```bash
source venv/bin/activate
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

#### Terminal 2: Start Frontend

```bash
cd frontend
npm run dev
```

#### Terminal 3 & 4: Start FL Clients (Optional - Backend auto-starts them)

The FastAPI backend automatically starts clients when you start an experiment via the UI. However, you can also start them manually:

```bash
# Terminal 3
source venv/bin/activate
python -m backend.fl.client_main --cid client1 --data-file client1_data.json --model-type distilbert --server-address localhost:8080

# Terminal 4
source venv/bin/activate
python -m backend.fl.client_main --cid client2 --data-file client2_data.json --model-type distilbert --server-address localhost:8080
```

### Running an Experiment

1. **Open Dashboard**: Navigate to `http://localhost:3000`

2. **Configure Experiment**:
   - Select model type (DistilBERT or TF-IDF)
   - Set number of FL rounds
   - Configure local epochs, batch size, learning rate
   - Set DP parameters (clipping norm, noise multiplier, delta)

3. **Start Experiment**: Click "Start Experiment"

4. **Monitor Progress**: 
   - Watch real-time metrics (accuracy, loss, epsilon)
   - View round-by-round statistics
   - See final confusion matrix after completion

### API Endpoints

- `GET /` - API information
- `POST /experiments/start` - Start a new FL experiment
- `GET /experiments/status` - Get current experiment status
- `GET /experiments/metrics` - Get experiment metrics
- `GET /experiments/{experiment_id}/metrics` - Get metrics for specific experiment
- `POST /experiments/stop` - Stop current experiment
- `POST /data/generate` - Regenerate synthetic datasets

## Project Structure

```
DocShield-FL/
├── backend/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application
│   ├── config.py               # Configuration management
│   ├── logging_utils.py         # Logging setup
│   ├── fl/
│   │   ├── __init__.py
│   │   ├── server.py           # Flower FL server with central DP
│   │   ├── client.py           # Flower FL client
│   │   ├── client_main.py      # Client entry point
│   │   ├── dp.py               # Central DP implementation
│   │   └── secure_agg.py       # Secure aggregation abstraction
│   └── ml/
│       ├── __init__.py
│       ├── models.py            # Model implementations
│       ├── data.py              # Dataset utilities
│       └── train_utils.py       # Training utilities
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   ├── components/
│   │   │   ├── ExperimentConfig.jsx
│   │   │   ├── MetricsDashboard.jsx
│   │   │   └── ConfusionMatrix.jsx
│   │   └── index.css
│   ├── package.json
│   └── vite.config.js
├── data/                        # Generated datasets
├── runs/                        # Experiment results
│   └── central_dp/
│       └── {experiment_id}/
│           ├── metrics.jsonl
│           └── final_metrics.json
├── scripts/
│   ├── run_server.sh
│   ├── run_client1.sh
│   └── run_client2.sh
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Configuration

Configuration can be set via environment variables or `.env` file:

```env
# Server Configuration
FL_SERVER_ADDRESS=0.0.0.0
FL_SERVER_PORT=8080
API_HOST=0.0.0.0
API_PORT=8000

# FL Configuration
NUM_CLIENTS=2
NUM_ROUNDS=10
LOCAL_EPOCHS=3
BATCH_SIZE=16
LEARNING_RATE=2e-5

# Model Configuration
MODEL_TYPE=distilbert
MAX_SEQUENCE_LENGTH=512

# Differential Privacy Configuration
CLIPPING_NORM=1.0
NOISE_MULTIPLIER=0.5
DELTA=1e-5
```

## Differential Privacy

### Central DP Implementation

The system implements central differential privacy at the aggregator:

1. **Gradient Clipping**: Updates are clipped to L2 norm `C` (clipping_norm)
2. **Gaussian Noise**: Noise is added to aggregated updates: `σ = noise_multiplier × C`
3. **Averaging**: Noised updates are averaged over participating clients
4. **Privacy Accounting**: Tracks cumulative (ε, δ) across rounds

### Privacy Budget

The privacy accountant uses composition theorems to track epsilon across rounds. For production use, consider integrating more sophisticated accounting methods (e.g., RDP accountant).

## Secure Aggregation

The `secure_aggregate()` function in `backend/fl/secure_agg.py` currently implements simple numeric aggregation. The interface is designed to be swapped with real secure aggregation protocols:

- Bonawitz et al. secure aggregation with masking
- Homomorphic encryption-based aggregation
- Secure multi-party computation protocols

## Metrics and Logging

### Metrics Storage

Experiment metrics are stored in `runs/central_dp/{experiment_id}/`:
- `metrics.jsonl`: Per-round metrics (one JSON object per line)
- `final_metrics.json`: Final test set evaluation results

### Logging

Logs are written to:
- Console (stdout)
- `runs/hacksecuredoc_{timestamp}.log`

## Extending the System

### Adding New Models

1. Implement model class in `backend/ml/models.py`
2. Register in `ModelRegistry.create_model()`
3. Ensure `get_trainable_params()` and `set_trainable_params()` methods

### Integrating Real Data

Replace synthetic data generation with your data loader:

1. Modify `backend/ml/data.py` to load your data format
2. Ensure data format: `[{"id": int, "text": str, "label": str, "label_id": int}, ...]`
3. Update data paths in `backend/config.py`

### Adding Real Secure Aggregation

1. Implement protocol in `backend/fl/secure_agg.py`
2. Replace `secure_aggregate()` implementation
3. Update server strategy to use new protocol

## Troubleshooting

### Common Issues

1. **Port conflicts**: Ensure ports 3000, 8000, 8080 are available
2. **Python version**: Use Python 3.10 or 3.11 (not 3.13+)
3. **Missing data**: Run `python -m backend.ml.data` to generate datasets
4. **Client connection**: Ensure FL server is running before clients start

### Debug Mode

Enable debug logging:

```python
# In backend/logging_utils.py
setup_logging(log_level="DEBUG")
```

## Performance Considerations

- **DistilBERT**: Requires ~2-4 GB RAM per client
- **TF-IDF**: Lightweight, suitable for resource-constrained environments
- **Training time**: ~5-10 minutes for 10 rounds with DistilBERT on CPU
- **GPU**: Optional but recommended for faster training

## Future Enhancements

- [ ] Client-side DP variant
- [ ] Real secure aggregation protocol implementation
- [ ] Support for multimodal models (LayoutLMv3)
- [ ] Advanced privacy accounting (RDP)
- [ ] Multi-node deployment support
- [ ] Model versioning and checkpointing

## License

[Specify your license]

## Citation

If you use this code, please cite:

```bibtex
@software{hacksecuredoc-fl,
  title = {HackSecureDoc-FL: Federated Document Classification with Central Differential Privacy},
  year = {2024},
  ...
}
```

## Contact

[Your contact information]

