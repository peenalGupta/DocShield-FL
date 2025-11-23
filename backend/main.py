"""FastAPI backend for HackSecureDoc-FL."""
import asyncio
import json
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import uuid

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from backend.config import settings
from backend.ml.models import ModelRegistry
from backend.ml.data import load_dataset, create_client_datasets
from backend.ml.train_utils import DocumentDataset, evaluate_model, compute_confusion_matrix
from backend.fl.server import create_strategy
from backend.logging_utils import setup_logging, get_logger
import flwr as fl
import torch
import numpy as np

# Setup logging
setup_logging(settings.runs_dir)
logger = get_logger(__name__)

# FastAPI app
app = FastAPI(title="HackSecureDoc-FL API", version="0.1.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
experiment_state = {
    "status": "idle",  # idle, running, completed, error
    "experiment_id": None,
    "config": None,
    "metrics": [],
    "round_metrics": [],
    "final_metrics": None,
    "error": None,
}

fl_server_process = None
fl_clients_processes = []


# Pydantic models
class ExperimentConfig(BaseModel):
    """Experiment configuration."""
    num_rounds: int = 10
    local_epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    model_type: str = "distilbert"  # "tfidf" or "distilbert"
    clipping_norm: float = 1.0
    noise_multiplier: float = 0.5
    delta: float = 1e-5


class ExperimentStatus(BaseModel):
    """Experiment status response."""
    status: str
    experiment_id: Optional[str] = None
    config: Optional[Dict] = None
    current_round: Optional[int] = None
    total_rounds: Optional[int] = None
    metrics: List[Dict] = []
    error: Optional[str] = None


# Metrics callback for FL server
def metrics_callback(round_num: int, metrics: Dict):
    """Callback to store metrics from FL rounds."""
    round_metric = {
        "round": round_num,
        "timestamp": datetime.now().isoformat(),
        **metrics
    }
    experiment_state["round_metrics"].append(round_metric)
    experiment_state["metrics"].append(round_metric)
    
    # Save to file
    experiment_id = experiment_state["experiment_id"]
    if experiment_id:
        runs_dir = settings.runs_dir / "central_dp" / experiment_id
        runs_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = runs_dir / "metrics.jsonl"
        with open(metrics_file, "a") as f:
            f.write(json.dumps(round_metric) + "\n")


def run_fl_server(config: ExperimentConfig, experiment_id: str):
    """Run Flower FL server in a separate process."""
    global experiment_state
    
    model = None
    try:
        # Create model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = ModelRegistry.create_model(
            model_type=config.model_type,
            num_classes=settings.num_classes
        )
        if config.model_type == "distilbert":
            model = model.to(device)
        
        # Create strategy
        strategy = create_strategy(
            model=model,
            clipping_norm=config.clipping_norm,
            noise_multiplier=config.noise_multiplier,
            delta=config.delta,
            num_rounds=config.num_rounds,
            local_epochs=config.local_epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            metrics_callback=metrics_callback,
        )
        
        # Start Flower server (blocking call)
        fl.server.start_server(
            server_address=f"{settings.fl_server_address}:{settings.fl_server_port}",
            config=fl.server.ServerConfig(num_rounds=config.num_rounds),
            strategy=strategy,
        )
        
        # After training completes, evaluate final model
        # Model state is in strategy.model
        evaluate_final_model(strategy.model, config, experiment_id)
        
        experiment_state["status"] = "completed"
        
    except Exception as e:
        logger.error(f"FL server error: {e}", exc_info=True)
        experiment_state["status"] = "error"
        experiment_state["error"] = str(e)


def evaluate_final_model(model, config: ExperimentConfig, experiment_id: str):
    """Evaluate final model on test set."""
    try:
        # Load test data
        test_data = load_dataset(settings.data_dir / settings.test_data_file)
        
        # Create dataset and dataloader
        if config.model_type == "distilbert":
            tokenizer = model.tokenizer
            device = next(model.parameters()).device
        else:
            tokenizer = None
            device = None
        
        test_dataset = DocumentDataset(
            test_data,
            tokenizer=tokenizer,
            max_length=settings.max_sequence_length
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False
        )
        
        # Evaluate
        if config.model_type == "distilbert":
            accuracy, loss, preds = evaluate_model(
                model, test_loader, device, tokenizer=tokenizer
            )
        else:
            texts = [item["text"] for item in test_data]
            labels = [item["label_id"] for item in test_data]
            preds = model.predict(texts)
            accuracy = np.mean(np.array(preds) == np.array(labels))
            loss = 1.0 - accuracy
        
        # Compute confusion matrix
        true_labels = [item["label_id"] for item in test_data]
        class_names = ["invoice", "contract", "hr_document", "other"]
        cm_data = compute_confusion_matrix(
            np.array(true_labels),
            preds,
            class_names
        )
        
        # Store final metrics
        experiment_state["final_metrics"] = {
            "test_accuracy": float(accuracy),
            "test_loss": float(loss),
            "confusion_matrix": cm_data,
            "timestamp": datetime.now().isoformat(),
        }
        
        # Save final metrics
        runs_dir = settings.runs_dir / "central_dp" / experiment_id
        final_metrics_file = runs_dir / "final_metrics.json"
        with open(final_metrics_file, "w") as f:
            json.dump(experiment_state["final_metrics"], f, indent=2)
        
        logger.info(f"Final model evaluation: accuracy={accuracy:.4f}, loss={loss:.4f}")
        
    except Exception as e:
        logger.error(f"Error evaluating final model: {e}", exc_info=True)


def start_clients(config: ExperimentConfig):
    """Start FL clients in separate processes."""
    global fl_clients_processes
    
    # Start client 1
    client1_process = subprocess.Popen(
        [
            "python", "-m", "backend.fl.client",
            "--cid", "client1",
            "--data-file", settings.client_1_data_file,
            "--model-type", config.model_type,
            "--server-address", f"{settings.fl_server_address}:{settings.fl_server_port}",
        ]
    )
    
    # Start client 2
    client2_process = subprocess.Popen(
        [
            "python", "-m", "backend.fl.client",
            "--cid", "client2",
            "--data-file", settings.client_2_data_file,
            "--model-type", config.model_type,
            "--server-address", f"{settings.fl_server_address}:{settings.fl_server_port}",
        ]
    )
    
    fl_clients_processes = [client1_process, client2_process]


@app.on_event("startup")
async def startup_event():
    """Initialize on startup."""
    # Ensure data exists
    if not (settings.data_dir / settings.client_1_data_file).exists():
        logger.info("Creating synthetic datasets...")
        create_client_datasets()
    logger.info("Backend API started")


@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "HackSecureDoc-FL API", "version": "0.1.0"}


@app.post("/experiments/start")
async def start_experiment(config: ExperimentConfig, background_tasks: BackgroundTasks):
    """Start a new FL experiment."""
    global experiment_state, fl_server_process
    
    if experiment_state["status"] == "running":
        raise HTTPException(status_code=400, detail="Experiment already running")
    
    # Generate experiment ID
    experiment_id = str(uuid.uuid4())
    
    # Reset state
    experiment_state = {
        "status": "running",
        "experiment_id": experiment_id,
        "config": config.dict(),
        "metrics": [],
        "round_metrics": [],
        "final_metrics": None,
        "error": None,
    }
    
    # Start clients in background
    start_clients(config)
    
    # Start FL server in background thread
    server_thread = threading.Thread(
        target=run_fl_server,
        args=(config, experiment_id),
        daemon=True
    )
    server_thread.start()
    
    return {
        "status": "started",
        "experiment_id": experiment_id,
        "config": config.dict()
    }


@app.get("/experiments/status")
async def get_experiment_status() -> ExperimentStatus:
    """Get current experiment status."""
    current_round = None
    total_rounds = None
    
    if experiment_state["config"]:
        total_rounds = experiment_state["config"].get("num_rounds")
        if experiment_state["round_metrics"]:
            current_round = experiment_state["round_metrics"][-1].get("round")
    
    return ExperimentStatus(
        status=experiment_state["status"],
        experiment_id=experiment_state["experiment_id"],
        config=experiment_state["config"],
        current_round=current_round,
        total_rounds=total_rounds,
        metrics=experiment_state["round_metrics"],
        error=experiment_state["error"],
    )


@app.get("/experiments/metrics")
async def get_metrics() -> Dict:
    """Get experiment metrics."""
    return {
        "round_metrics": experiment_state["round_metrics"],
        "final_metrics": experiment_state["final_metrics"],
    }


@app.get("/experiments/{experiment_id}/metrics")
async def get_experiment_metrics(experiment_id: str) -> Dict:
    """Get metrics for a specific experiment."""
    runs_dir = settings.runs_dir / "central_dp" / experiment_id
    
    if not runs_dir.exists():
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    # Load metrics
    metrics_file = runs_dir / "metrics.jsonl"
    round_metrics = []
    if metrics_file.exists():
        with open(metrics_file, "r") as f:
            for line in f:
                round_metrics.append(json.loads(line))
    
    # Load final metrics
    final_metrics_file = runs_dir / "final_metrics.json"
    final_metrics = None
    if final_metrics_file.exists():
        with open(final_metrics_file, "r") as f:
            final_metrics = json.load(f)
    
    return {
        "experiment_id": experiment_id,
        "round_metrics": round_metrics,
        "final_metrics": final_metrics,
    }


@app.post("/experiments/stop")
async def stop_experiment():
    """Stop current experiment."""
    global experiment_state, fl_server_process, fl_clients_processes
    
    if experiment_state["status"] != "running":
        raise HTTPException(status_code=400, detail="No experiment running")
    
    # Terminate processes
    if fl_server_process:
        fl_server_process.terminate()
    
    for process in fl_clients_processes:
        if process:
            process.terminate()
    
    experiment_state["status"] = "stopped"
    
    return {"status": "stopped"}


@app.post("/data/generate")
async def generate_data():
    """Generate synthetic datasets."""
    try:
        create_client_datasets()
        return {"status": "success", "message": "Datasets generated"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )

