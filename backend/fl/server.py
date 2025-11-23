"""Flower FL server with central DP and secure aggregation."""
import torch
from typing import List, Tuple, Dict, Optional
import flwr as fl
from flwr.server.strategy import Strategy
from flwr.common import Parameters, FitRes, Scalar
import numpy as np

from backend.fl.dp import apply_central_dp, PrivacyAccountant
from backend.fl.secure_agg import secure_aggregate
from backend.config import settings
from backend.logging_utils import get_logger

logger = get_logger(__name__)


class CentralDPStrategy(fl.server.strategy.Strategy):
    """Custom Flower strategy with central DP and secure aggregation."""
    
    def __init__(
        self,
        model,
        clipping_norm: float = 1.0,
        noise_multiplier: float = 0.5,
        delta: float = 1e-5,
        min_available_clients: int = 2,
        min_fit_clients: int = 2,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        on_fit_config_fn=None,
        on_evaluate_config_fn=None,
        initial_parameters: Optional[Parameters] = None,
        metrics_callback=None,
    ):
        super().__init__()
        self.model = model
        self.clipping_norm = clipping_norm
        self.noise_multiplier = noise_multiplier
        self.delta = delta
        self.min_available_clients = min_available_clients
        self.min_fit_clients = min_fit_clients
        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.on_fit_config_fn = on_fit_config_fn
        self.on_evaluate_config_fn = on_evaluate_config_fn
        self.initial_parameters = initial_parameters
        self.metrics_callback = metrics_callback
        
        # Privacy accountant
        self.privacy_accountant = PrivacyAccountant(delta=delta)
        
        # Track rounds
        self.current_round = 0
        
        # Metrics storage
        self.round_metrics = []
    
    def initialize_parameters(self, client_manager) -> Optional[Parameters]:
        """Initialize global model parameters."""
        if self.initial_parameters is not None:
            return self.initial_parameters
        
        # Get initial parameters from model
        params = self.model.get_trainable_params()
        return self._params_to_flower(params)
    
    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager
    ) -> List[Tuple]:
        """Configure clients for training."""
        self.current_round = server_round
        
        # Sample clients
        sample_size, min_num_clients = self.num_fit_clients(
            client_manager.num_available()
        )
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=min_num_clients
        )
        
        # Configure clients
        config = {}
        if self.on_fit_config_fn is not None:
            config = self.on_fit_config_fn(server_round)
        
        return [(client, parameters, config) for client in clients]
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple],
        failures: List,
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate client updates with central DP."""
        if not results:
            return None, {}
        
        # Get current global parameters
        current_params = self.model.get_trainable_params()
        
        # Extract updates from clients (compute difference from current)
        client_updates = []
        num_samples = []
        
        for client, fit_res in results:
            if fit_res.num_examples == 0:
                continue
            
            # Convert Flower parameters to dict
            client_params = self._flower_to_params(fit_res.parameters)
            
            # Compute update (difference from current)
            update = {}
            for name in client_params.keys():
                if name in current_params:
                    update[name] = client_params[name] - current_params[name]
                else:
                    update[name] = client_params[name]
            
            client_updates.append(update)
            num_samples.append(fit_res.num_examples)
        
        if not client_updates:
            logger.warning("No valid client updates to aggregate")
            return None, {}
        
        # Secure aggregation (placeholder - currently simple sum)
        aggregated_updates = secure_aggregate(client_updates)
        
        # Apply central DP
        num_clients = len(client_updates)
        dp_updates = apply_central_dp(
            aggregated_updates=aggregated_updates,
            clipping_norm=self.clipping_norm,
            noise_multiplier=self.noise_multiplier,
            num_clients=num_clients
        )
        
        # Update global model (add DP-noised updates to current)
        new_params = {}
        for name in current_params.keys():
            if name in dp_updates:
                new_params[name] = current_params[name] + dp_updates[name]
            else:
                new_params[name] = current_params[name]
        
        self.model.set_trainable_params(new_params)
        
        # Compute privacy budget
        sampling_rate = num_clients / max(1, self.min_available_clients)
        epsilon = self.privacy_accountant.add_round(
            noise_multiplier=self.noise_multiplier,
            sampling_rate=sampling_rate,
            round_num=server_round
        )
        
        # Convert back to Flower parameters (use updated model params)
        updated_params = self.model.get_trainable_params()
        parameters_aggregated = self._params_to_flower(updated_params)
        
        # Prepare metrics
        metrics_aggregated = {
            "num_clients": num_clients,
            "total_samples": sum(num_samples),
            "epsilon": epsilon,
            "delta": self.delta,
        }
        
        # Store round metrics
        round_metric = {
            "round": server_round,
            "num_clients": num_clients,
            "epsilon": epsilon,
        }
        self.round_metrics.append(round_metric)
        
        # Call metrics callback if provided
        if self.metrics_callback:
            self.metrics_callback(server_round, metrics_aggregated)
        
        logger.info(
            f"Round {server_round}: Aggregated {num_clients} clients, "
            f"epsilon={epsilon:.4f}"
        )
        
        return parameters_aggregated, metrics_aggregated
    
    def configure_evaluate(
        self, server_round: int, parameters: Parameters, client_manager
    ) -> List[Tuple]:
        """Configure clients for evaluation."""
        if self.fraction_evaluate == 0.0:
            return []
        
        sample_size, min_num_clients = self.num_evaluation_clients(
            client_manager.num_available()
        )
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=min_num_clients
        )
        
        config = {}
        if self.on_evaluate_config_fn is not None:
            config = self.on_evaluate_config_fn(server_round)
        
        return [(client, parameters, config) for client in clients]
    
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple],
        failures: List,
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """Aggregate evaluation results."""
        if not results:
            return None, {}
        
        # Weighted average of metrics
        total_samples = sum(r.num_examples for _, r in results)
        weighted_metrics = {}
        
        for _, fit_res in results:
            for key, value in fit_res.metrics.items():
                if key not in weighted_metrics:
                    weighted_metrics[key] = 0.0
                weighted_metrics[key] += value * fit_res.num_examples
        
        # Normalize
        for key in weighted_metrics:
            weighted_metrics[key] /= total_samples
        
        metrics_aggregated = {
            "num_clients": len(results),
            "total_samples": total_samples,
            **weighted_metrics
        }
        
        # Update round metrics with evaluation results
        if self.round_metrics and len(self.round_metrics) > 0:
            self.round_metrics[-1].update(weighted_metrics)
        
        return None, metrics_aggregated
    
    def evaluate(
        self, server_round: int, parameters: Parameters
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        """Server-side evaluation (optional)."""
        return None
    
    def num_fit_clients(self, num_available_clients: int) -> Tuple[int, int]:
        """Return number of clients for training."""
        num_clients = int(num_available_clients * self.fraction_fit)
        return max(num_clients, self.min_fit_clients), self.min_fit_clients
    
    def num_evaluation_clients(self, num_available_clients: int) -> Tuple[int, int]:
        """Return number of clients for evaluation."""
        num_clients = int(num_available_clients * self.fraction_evaluate)
        return max(num_clients, 1), 1
    
    def _params_to_flower(self, params: Dict[str, torch.Tensor]) -> Parameters:
        """Convert model parameters to Flower Parameters format."""
        tensors = []
        for name, tensor in sorted(params.items()):
            if isinstance(tensor, torch.Tensor):
                tensors.append(tensor.cpu().numpy().tobytes())
            else:
                # Handle numpy arrays (for TF-IDF)
                tensors.append(np.array(tensor).tobytes())
        return Parameters(tensors=tensors, tensor_type="numpy.ndarray")
    
    def _flower_to_params(self, parameters: Parameters) -> Dict[str, torch.Tensor]:
        """Convert Flower Parameters to model parameters dict."""
        # Get parameter shapes from model
        shapes = self.model.get_param_shapes()
        
        params = {}
        idx = 0
        for name in sorted(shapes.keys()):
            shape = shapes[name]
            
            # Extract bytes and reshape
            tensor_bytes = parameters.tensors[idx]
            tensor_np = np.frombuffer(tensor_bytes, dtype=np.float32).reshape(shape)
            params[name] = torch.from_numpy(tensor_np)
            
            idx += 1
        
        return params


def create_strategy(
    model,
    clipping_norm: float = 1.0,
    noise_multiplier: float = 0.5,
    delta: float = 1e-5,
    num_rounds: int = 10,
    local_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    metrics_callback=None,
) -> CentralDPStrategy:
    """Create and configure the central DP strategy."""
    
    def fit_config(server_round: int) -> Dict[str, Scalar]:
        """Return training configuration for clients."""
        return {
            "server_round": server_round,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
        }
    
    def eval_config(server_round: int) -> Dict[str, Scalar]:
        """Return evaluation configuration for clients."""
        return {
            "server_round": server_round,
            "batch_size": batch_size,
        }
    
    strategy = CentralDPStrategy(
        model=model,
        clipping_norm=clipping_norm,
        noise_multiplier=noise_multiplier,
        delta=delta,
        min_available_clients=settings.num_clients,
        min_fit_clients=settings.num_clients,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=eval_config,
        metrics_callback=metrics_callback,
    )
    
    return strategy

