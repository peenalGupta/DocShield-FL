"""Central Differential Privacy implementation."""
import torch
import numpy as np
from typing import Dict, List, Tuple
import math


def clip_gradients(updates: Dict[str, torch.Tensor], clipping_norm: float) -> Dict[str, torch.Tensor]:
    """Clip gradients/updates to a maximum L2 norm."""
    # Flatten all updates into a single vector
    flat_updates = []
    shapes = {}
    for name, tensor in updates.items():
        shapes[name] = tensor.shape
        flat_updates.append(tensor.flatten())
    
    flat_vector = torch.cat(flat_updates)
    norm = torch.norm(flat_vector)
    
    # Clip if norm exceeds threshold
    if norm > clipping_norm:
        flat_vector = flat_vector * (clipping_norm / norm)
    
    # Reshape back
    clipped_updates = {}
    idx = 0
    for name, shape in shapes.items():
        size = np.prod(shape)
        clipped_updates[name] = flat_vector[idx:idx+size].reshape(shape)
        idx += size
    
    return clipped_updates


def add_gaussian_noise(
    updates: Dict[str, torch.Tensor],
    noise_multiplier: float,
    clipping_norm: float
) -> Dict[str, torch.Tensor]:
    """Add Gaussian noise to updates for differential privacy."""
    device = next(iter(updates.values())).device
    
    # Flatten all updates
    flat_updates = []
    shapes = {}
    for name, tensor in updates.items():
        shapes[name] = tensor.shape
        flat_updates.append(tensor.flatten())
    
    flat_vector = torch.cat(flat_updates)
    
    # Calculate noise scale: sigma = noise_multiplier * clipping_norm
    noise_scale = noise_multiplier * clipping_norm
    
    # Add Gaussian noise
    noise = torch.normal(0, noise_scale, size=flat_vector.shape, device=device)
    noisy_vector = flat_vector + noise
    
    # Reshape back
    noisy_updates = {}
    idx = 0
    for name, shape in shapes.items():
        size = np.prod(shape)
        noisy_updates[name] = noisy_vector[idx:idx+size].reshape(shape)
        idx += size
    
    return noisy_updates


def apply_central_dp(
    aggregated_updates: Dict[str, torch.Tensor],
    clipping_norm: float,
    noise_multiplier: float,
    num_clients: int
) -> Dict[str, torch.Tensor]:
    """Apply central differential privacy to aggregated updates.
    
    Steps:
    1. Clip the aggregated update
    2. Add Gaussian noise
    3. Average over number of clients
    """
    # Clip aggregated updates
    clipped = clip_gradients(aggregated_updates, clipping_norm)
    
    # Add Gaussian noise
    noisy = add_gaussian_noise(clipped, noise_multiplier, clipping_norm)
    
    # Average over number of clients
    averaged = {}
    for name, tensor in noisy.items():
        averaged[name] = tensor / num_clients
    
    return averaged


class PrivacyAccountant:
    """Tracks privacy budget (epsilon, delta) across FL rounds."""
    
    def __init__(self, delta: float = 1e-5):
        self.delta = delta
        self.rounds = []
    
    def compute_epsilon(
        self,
        noise_multiplier: float,
        sampling_rate: float,
        num_rounds: int
    ) -> float:
        """Compute epsilon using composition theorem.
        
        Uses the advanced composition theorem for approximate DP.
        This is a simplified version; for production, use more sophisticated
        accounting (e.g., RDP accountant).
        """
        # Simplified epsilon calculation using composition
        # For more accurate accounting, use RDP or moment accountant
        
        # Per-round epsilon (simplified)
        # Using the formula: epsilon = sqrt(2 * k * ln(1/delta)) * noise_multiplier
        # where k is the number of rounds
        
        # More accurate: use composition for subsampled Gaussian mechanism
        # This is a simplified approximation
        per_round_epsilon = sampling_rate / noise_multiplier
        
        # Composition: sqrt(2 * num_rounds * ln(1/delta)) * per_round_epsilon
        # This is a loose bound; tighter bounds require RDP accounting
        epsilon = math.sqrt(2 * num_rounds * math.log(1 / self.delta)) * per_round_epsilon
        
        return epsilon
    
    def add_round(
        self,
        noise_multiplier: float,
        sampling_rate: float,
        round_num: int
    ):
        """Add a round and compute cumulative epsilon."""
        epsilon = self.compute_epsilon(noise_multiplier, sampling_rate, round_num)
        self.rounds.append({
            "round": round_num,
            "epsilon": epsilon,
            "delta": self.delta,
            "noise_multiplier": noise_multiplier,
            "sampling_rate": sampling_rate
        })
        return epsilon
    
    def get_current_epsilon(self) -> float:
        """Get current cumulative epsilon."""
        if not self.rounds:
            return 0.0
        return self.rounds[-1]["epsilon"]
    
    def get_history(self) -> List[Dict]:
        """Get privacy budget history."""
        return self.rounds.copy()

