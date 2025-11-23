"""Flower FL client implementation."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple
import flwr as fl
from flwr.common import Parameters, Scalar
import numpy as np

from backend.ml.models import ModelRegistry
from backend.ml.data import load_dataset, DocumentDataset
from backend.ml.train_utils import evaluate_model
from backend.config import settings
from backend.logging_utils import get_logger

logger = get_logger(__name__)


class FLClient(fl.client.NumPyClient):
    """Federated learning client."""
    
    def __init__(
        self,
        cid: str,
        data_file: str,
        model_type: str = "distilbert",
        device: torch.device = None,
    ):
        self.cid = cid
        self.data_file = data_file
        self.model_type = model_type
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load data
        data_path = settings.data_dir / data_file
        self.train_data = load_dataset(data_path)
        
        # Create model
        self.model = ModelRegistry.create_model(
            model_type=model_type,
            num_classes=settings.num_classes
        )
        
        if model_type == "distilbert":
            self.model = self.model.to(self.device)
            self.tokenizer = self.model.tokenizer
        else:
            self.tokenizer = None
        
        # Create datasets
        self.train_dataset = DocumentDataset(
            self.train_data,
            tokenizer=self.tokenizer,
            max_length=settings.max_sequence_length
        )
        
        logger.info(f"Client {cid} initialized with {len(self.train_data)} samples")
    
    def get_parameters(self, config: Dict[str, Scalar]) -> List[np.ndarray]:
        """Return current model parameters."""
        params = self.model.get_trainable_params()
        
        if self.model_type == "distilbert":
            # Convert torch tensors to numpy, sorted by name for consistency
            return [param.cpu().numpy() for _, param in sorted(params.items())]
        else:
            # TF-IDF model returns numpy arrays, sorted by name
            return [param for _, param in sorted(params.items())]
    
    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """Set model parameters from server."""
        # Get parameter names and shapes
        if self.model_type == "distilbert":
            shapes = self.model.get_param_shapes()
            params_dict = {}
            idx = 0
            for name in sorted(shapes.keys()):
                shape = shapes[name]
                param_np = parameters[idx]
                if isinstance(param_np, bytes):
                    param_np = np.frombuffer(param_np, dtype=np.float32)
                elif not isinstance(param_np, np.ndarray):
                    param_np = np.array(param_np)
                # Reshape if needed
                if param_np.size == np.prod(shape):
                    param_np = param_np.reshape(shape)
                params_dict[name] = torch.from_numpy(param_np).to(self.device)
                idx += 1
            self.model.set_trainable_params(params_dict)
        else:
            # TF-IDF model
            param_names = sorted(self.model.get_trainable_params().keys())
            params_dict = {}
            for i, name in enumerate(param_names):
                param = parameters[i]
                if isinstance(param, bytes):
                    param = np.frombuffer(param, dtype=np.float32)
                elif not isinstance(param, np.ndarray):
                    param = np.array(param)
                params_dict[name] = param
            self.model.set_trainable_params(params_dict)
    
    def fit(
        self, parameters: List[np.ndarray], config: Dict[str, Scalar]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Scalar]]:
        """Train model on local data."""
        # Set parameters from server
        self.set_parameters(parameters)
        
        # Get training config
        local_epochs = int(config.get("local_epochs", settings.local_epochs))
        batch_size = int(config.get("batch_size", settings.batch_size))
        learning_rate = float(config.get("learning_rate", settings.learning_rate))
        
        # Create data loader
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        
        # Train model
        if self.model_type == "distilbert":
            self._train_transformer(train_loader, local_epochs, learning_rate)
        else:
            self._train_tfidf()
        
        # Get updated parameters
        updated_params = self.get_parameters({})
        
        # Return parameters, number of samples, and metrics
        num_samples = len(self.train_data)
        metrics = {"client_id": self.cid}
        
        return updated_params, num_samples, metrics
    
    def evaluate(
        self, parameters: List[np.ndarray], config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        """Evaluate model on local data."""
        # Set parameters from server
        self.set_parameters(parameters)
        
        # Get config
        batch_size = int(config.get("batch_size", settings.batch_size))
        
        # Create data loader
        eval_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        # Evaluate
        if self.model_type == "distilbert":
            accuracy, loss, _ = evaluate_model(
                self.model,
                eval_loader,
                self.device,
                tokenizer=self.tokenizer
            )
        else:
            # For TF-IDF, evaluate differently
            texts = [item["text"] for item in self.train_data]
            labels = [item["label_id"] for item in self.train_data]
            preds = self.model.predict(texts)
            accuracy = np.mean(np.array(preds) == np.array(labels))
            loss = 1.0 - accuracy  # Simplified loss
        
        num_samples = len(self.train_data)
        metrics = {
            "accuracy": float(accuracy),
            "loss": float(loss),
            "client_id": self.cid
        }
        
        return float(loss), num_samples, metrics
    
    def _train_transformer(
        self, train_loader: DataLoader, epochs: int, learning_rate: float
    ):
        """Train transformer model."""
        self.model.train()
        
        # Only train the classification head
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch in train_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            logger.debug(
                f"Client {self.cid} - Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(train_loader):.4f}"
            )
    
    def _train_tfidf(self):
        """Train TF-IDF model."""
        texts = [item["text"] for item in self.train_data]
        labels = [item["label_id"] for item in self.train_data]
        self.model.fit(texts, labels)


def create_client(
    cid: str,
    data_file: str,
    model_type: str = "distilbert",
    server_address: str = "localhost:8080",
) -> None:
    """Create and start a Flower client."""
    client = FLClient(cid=cid, data_file=data_file, model_type=model_type)
    
    # Start client
    fl.client.start_numpy_client(
        server_address=server_address,
        client=client
    )

