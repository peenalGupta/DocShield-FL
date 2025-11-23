"""Training utilities for HackSecureDoc-FL."""
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


class DocumentDataset(Dataset):
    """PyTorch dataset for document classification."""
    
    def __init__(self, data: List[Dict], tokenizer=None, max_length: int = 512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        text = item["text"]
        label = item["label_id"]
        
        if self.tokenizer:
            # For transformer models
            encoding = self.tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt"
            )
            return {
                "input_ids": encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
                "labels": torch.tensor(label, dtype=torch.long)
            }
        else:
            # For TF-IDF models, return raw text and label
            return {"text": text, "labels": torch.tensor(label, dtype=torch.long)}


def evaluate_model(
    model,
    dataloader: DataLoader,
    device: torch.device,
    tokenizer=None
) -> Tuple[float, float, np.ndarray]:
    """Evaluate model and return accuracy, loss, and predictions."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    criterion = torch.nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].to(device)
            
            if tokenizer:
                # Transformer model
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
            else:
                # TF-IDF model (handled differently)
                logits = model(batch)
                logits = torch.tensor(logits, dtype=torch.float32).to(device)
            
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    avg_loss = total_loss / len(dataloader)
    
    return accuracy, avg_loss, np.array(all_preds)


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict:
    """Compute confusion matrix and return as dictionary."""
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        "matrix": cm.tolist(),
        "class_names": class_names,
        "report": classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    }

