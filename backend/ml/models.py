"""Model implementations for HackSecureDoc-FL."""
import torch
import torch.nn as nn
from typing import Dict, List, Optional
from transformers import DistilBertModel, DistilBertTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np
import pickle
from pathlib import Path


class ModelRegistry:
    """Registry for model types."""
    
    @staticmethod
    def create_model(model_type: str, num_classes: int = 4, **kwargs):
        """Create a model instance."""
        if model_type == "tfidf":
            return TfidfLogisticRegression(num_classes=num_classes, **kwargs)
        elif model_type == "distilbert":
            return DistilBERTClassifier(num_classes=num_classes, **kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")


class TfidfLogisticRegression:
    """TF-IDF + Logistic Regression classifier."""
    
    def __init__(self, num_classes: int = 4, max_features: int = 5000):
        self.num_classes = num_classes
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
        self.classifier = LogisticRegression(max_iter=1000, random_state=42)
        self.is_fitted = False
    
    def fit(self, texts: List[str], labels: List[int]):
        """Train the model."""
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, labels)
        self.is_fitted = True
    
    def predict(self, texts: List[str]) -> np.ndarray:
        """Predict labels."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        X = self.vectorizer.transform(texts)
        return self.classifier.predict(X)
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Predict probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        X = self.vectorizer.transform(texts)
        return self.classifier.predict_proba(X)
    
    def __call__(self, batch: Dict) -> np.ndarray:
        """Forward pass for batch processing."""
        texts = batch["text"]
        if isinstance(texts, str):
            texts = [texts]
        logits = self.predict_proba(texts)
        return logits
    
    def get_trainable_params(self) -> Dict[str, np.ndarray]:
        """Get trainable parameters (for FL compatibility)."""
        # For TF-IDF, we return the classifier coefficients
        return {
            "coef": self.classifier.coef_,
            "intercept": self.classifier.intercept_
        }
    
    def set_trainable_params(self, params: Dict[str, np.ndarray]):
        """Set trainable parameters."""
        self.classifier.coef_ = params["coef"]
        self.classifier.intercept_ = params["intercept"]
    
    def save(self, path: Path):
        """Save model to disk."""
        with open(path, "wb") as f:
            pickle.dump({
                "vectorizer": self.vectorizer,
                "classifier": self.classifier,
                "num_classes": self.num_classes
            }, f)
    
    @classmethod
    def load(cls, path: Path):
        """Load model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        model = cls(num_classes=data["num_classes"])
        model.vectorizer = data["vectorizer"]
        model.classifier = data["classifier"]
        model.is_fitted = True
        return model


class DistilBERTClassifier(nn.Module):
    """DistilBERT-based classifier with trainable head."""
    
    def __init__(
        self,
        num_classes: int = 4,
        model_name: str = "distilbert-base-uncased",
        freeze_base: bool = True,
        hidden_dim: int = 768
    ):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = model_name
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        
        # Load pretrained DistilBERT
        self.bert = DistilBertModel.from_pretrained(model_name)
        
        # Freeze base layers if requested
        if freeze_base:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # Trainable classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, input_ids=None, attention_mask=None, labels=None):
        """Forward pass."""
        # Get BERT embeddings
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]  # [CLS] token
        
        # Classification head
        logits = self.classifier(pooled_output)
        
        return type('Output', (), {'logits': logits})()
    
    def get_trainable_params(self) -> Dict[str, torch.Tensor]:
        """Get trainable parameters (only the classification head)."""
        params = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                params[name] = param.data.clone()
        return params
    
    def set_trainable_params(self, params: Dict[str, torch.Tensor]):
        """Set trainable parameters."""
        for name, param in self.named_parameters():
            if param.requires_grad and name in params:
                param.data = params[name].clone()
    
    def get_param_shapes(self) -> Dict[str, tuple]:
        """Get shapes of trainable parameters."""
        shapes = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                shapes[name] = tuple(param.shape)
        return shapes
    
    def save(self, path: Path):
        """Save model to disk."""
        torch.save({
            "model_state_dict": self.state_dict(),
            "num_classes": self.num_classes,
            "model_name": self.model_name,
        }, path)
    
    @classmethod
    def load(cls, path: Path, device: torch.device = None):
        """Load model from disk."""
        checkpoint = torch.load(path, map_location=device)
        model = cls(
            num_classes=checkpoint["num_classes"],
            model_name=checkpoint.get("model_name", "distilbert-base-uncased")
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        if device:
            model = model.to(device)
        return model

