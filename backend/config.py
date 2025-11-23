"""Configuration management for HackSecureDoc-FL."""
import os
from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings."""
    
    # Server Configuration
    fl_server_address: str = "0.0.0.0"
    fl_server_port: int = 8080
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    
    # FL Configuration
    num_clients: int = 2
    num_rounds: int = 10
    local_epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    
    # Model Configuration
    model_type: Literal["tfidf", "distilbert"] = "distilbert"
    max_sequence_length: int = 512
    num_classes: int = 4
    
    # Differential Privacy Configuration
    clipping_norm: float = 1.0
    noise_multiplier: float = 0.5
    delta: float = 1e-5
    
    # Data Configuration
    data_dir: Path = Path("./data")
    runs_dir: Path = Path("./runs")
    
    # Client Configuration
    client_1_data_file: str = "client1_data.json"
    client_2_data_file: str = "client2_data.json"
    test_data_file: str = "test_data.json"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()

# Ensure directories exist
settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.runs_dir.mkdir(parents=True, exist_ok=True)
(settings.runs_dir / "central_dp").mkdir(parents=True, exist_ok=True)

