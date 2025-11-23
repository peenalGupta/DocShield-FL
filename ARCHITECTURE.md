# Architecture Overview

## System Components

### 1. Backend (FastAPI)
- **Location**: `backend/main.py`
- **Port**: 8000
- **Responsibilities**:
  - Experiment orchestration
  - FL server lifecycle management
  - Metrics collection and storage
  - REST API endpoints

### 2. FL Server (Flower)
- **Location**: `backend/fl/server.py`
- **Port**: 8080
- **Responsibilities**:
  - Federated learning coordination
  - Central DP application
  - Secure aggregation
  - Model parameter distribution

### 3. FL Clients (Flower)
- **Location**: `backend/fl/client.py`
- **Count**: 2 (configurable)
- **Responsibilities**:
  - Local model training
  - Parameter updates
  - Local evaluation

### 4. Frontend (React + Vite)
- **Location**: `frontend/`
- **Port**: 3000
- **Responsibilities**:
  - Experiment configuration UI
  - Real-time metrics visualization
  - Confusion matrix display

## Data Flow

```
1. User configures experiment via UI
   ↓
2. Frontend sends POST /experiments/start
   ↓
3. Backend starts FL server (thread)
   ↓
4. Backend starts FL clients (processes)
   ↓
5. FL Server coordinates training rounds:
   - Clients train locally
   - Clients send updates
   - Server aggregates with secure aggregation
   - Server applies central DP
   - Server broadcasts updated model
   ↓
6. Metrics collected and stored
   ↓
7. Final model evaluated on test set
   ↓
8. Results displayed in UI
```

## Privacy Flow

### Central DP Process

1. **Client Updates**: Clients send model parameter updates
2. **Secure Aggregation**: Updates are aggregated (currently simple sum)
3. **Clipping**: Aggregated updates clipped to L2 norm C
4. **Noise Addition**: Gaussian noise added (σ = noise_multiplier × C)
5. **Averaging**: Noised updates averaged over clients
6. **Privacy Accounting**: Epsilon tracked across rounds

## Model Architecture

### DistilBERT (Default)
- **Base**: Pretrained DistilBERT (frozen)
- **Head**: Trainable classification head
- **Output**: 4 classes (invoice, contract, hr_document, other)

### TF-IDF + Logistic Regression
- **Features**: TF-IDF vectors (max 5000 features)
- **Classifier**: Logistic Regression
- **Output**: 4 classes

## File Structure

```
backend/
├── main.py              # FastAPI app
├── config.py            # Configuration
├── logging_utils.py      # Logging
├── fl/
│   ├── server.py        # FL server + strategy
│   ├── client.py        # FL client
│   ├── dp.py            # Central DP
│   └── secure_agg.py    # Secure aggregation
└── ml/
    ├── models.py         # Model implementations
    ├── data.py          # Data utilities
    └── train_utils.py   # Training utilities

frontend/
├── src/
│   ├── App.jsx          # Main app
│   └── components/      # UI components
└── package.json

data/                    # Generated datasets
runs/                    # Experiment results
```

## Configuration

Configuration is managed via:
- Environment variables (`.env` file)
- `backend/config.py` (Pydantic settings)
- UI form (experiment-specific)

## Deployment Options

### Option 1: Docker Compose (Recommended)
All services in containers, orchestrated via docker-compose.yml

### Option 2: Manual
Run each component in separate terminals:
- Backend API
- Frontend dev server
- FL clients (optional, auto-started by backend)

## Security Considerations

1. **Secure Aggregation**: Currently placeholder, ready for cryptographic protocols
2. **DP Parameters**: Configurable privacy-utility tradeoff
3. **Network**: All communication over localhost (development)
4. **Data**: Synthetic data for MVP, real data integration ready

## Extensibility

The system is designed for easy extension:

1. **New Models**: Add to `ModelRegistry`
2. **Real Secure Aggregation**: Replace `secure_aggregate()` implementation
3. **Client-side DP**: Add DP at client level (future variant)
4. **Multimodal Models**: LayoutLMv3 integration ready
5. **Multi-node**: Architecture supports distributed deployment

