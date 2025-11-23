"""Data utilities and synthetic dataset generation."""
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple
from backend.config import settings


# Synthetic document templates for each class
DOCUMENT_TEMPLATES = {
    "invoice": [
        "Invoice number {num} dated {date}. Total amount due: ${amount}. Payment terms: Net 30 days.",
        "Invoice #{num} for services rendered. Amount: ${amount}. Due date: {date}. Please remit payment.",
        "Billing invoice {num}. Date: {date}. Subtotal: ${amount}. Tax included. Payment required.",
        "Invoice {num} - Professional services. Amount: ${amount}. Invoice date: {date}. Terms: 30 days.",
    ],
    "contract": [
        "This agreement is entered into on {date} between Party A and Party B. Term: {term} months.",
        "Service agreement dated {date}. Scope of work includes {scope}. Duration: {term} months.",
        "Contract {num} effective {date}. Parties agree to terms and conditions for {term} months.",
        "Master service agreement dated {date}. Contract term: {term} months. Renewal options available.",
    ],
    "hr_document": [
        "Employee performance review for {name}. Period: {period}. Rating: {rating}. Comments: {comments}.",
        "HR document: Employee onboarding checklist for {name}. Start date: {date}. Department: {dept}.",
        "Human resources file: {name} - {type}. Date: {date}. Status: {status}. Notes: {notes}.",
        "HR record: Employee {name}. Document type: {type}. Date created: {date}. Classification: {class}.",
    ],
    "other": [
        "General document {num}. Date: {date}. Category: {cat}. Description: {desc}.",
        "Miscellaneous document dated {date}. Reference: {ref}. Content: {content}.",
        "Document {num} - {type}. Created: {date}. Subject: {subject}. Notes: {notes}.",
        "File {num} dated {date}. Type: {type}. Details: {details}. Classification pending.",
    ],
}


def generate_synthetic_document(class_name: str, doc_id: int) -> str:
    """Generate a synthetic document for a given class."""
    templates = DOCUMENT_TEMPLATES[class_name]
    template = random.choice(templates)
    
    # Fill template with random values
    replacements = {
        "num": str(doc_id),
        "date": f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        "amount": f"{random.randint(100, 10000)}.{random.randint(10, 99)}",
        "term": str(random.randint(6, 36)),
        "name": f"Employee_{random.randint(1, 100)}",
        "period": f"Q{random.randint(1, 4)} 2024",
        "rating": random.choice(["Excellent", "Good", "Satisfactory", "Needs Improvement"]),
        "comments": "Performance review completed.",
        "dept": random.choice(["Engineering", "Sales", "Marketing", "Operations"]),
        "type": random.choice(["Review", "Onboarding", "Termination", "Promotion"]),
        "status": random.choice(["Active", "Pending", "Completed"]),
        "class": random.choice(["Confidential", "Internal", "Public"]),
        "cat": random.choice(["General", "Administrative", "Reference"]),
        "desc": "General purpose document.",
        "ref": f"REF-{random.randint(1000, 9999)}",
        "content": "Document content placeholder.",
        "subject": "General subject matter",
        "notes": "Additional notes and information.",
        "details": "Document details and metadata.",
        "scope": "Service delivery and support",
    }
    
    return template.format(**replacements)


def generate_synthetic_dataset(
    num_samples_per_class: int = 50,
    classes: List[str] = None
) -> List[Dict[str, str]]:
    """Generate a synthetic dataset."""
    if classes is None:
        classes = list(DOCUMENT_TEMPLATES.keys())
    
    dataset = []
    doc_id = 1
    
    for class_name in classes:
        for _ in range(num_samples_per_class):
            text = generate_synthetic_document(class_name, doc_id)
            dataset.append({
                "id": doc_id,
                "text": text,
                "label": class_name,
                "label_id": classes.index(class_name)
            })
            doc_id += 1
    
    return dataset


def save_dataset(dataset: List[Dict], filepath: Path):
    """Save dataset to JSON file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(dataset, f, indent=2)


def load_dataset(filepath: Path) -> List[Dict]:
    """Load dataset from JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


def split_dataset(
    dataset: List[Dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Split dataset into train, validation, and test sets."""
    random.shuffle(dataset)
    
    n = len(dataset)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train = dataset[:train_end]
    val = dataset[train_end:val_end]
    test = dataset[val_end:]
    
    return train, val, test


def create_client_datasets():
    """Create synthetic datasets for clients and test set."""
    data_dir = settings.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate full dataset
    full_dataset = generate_synthetic_dataset(num_samples_per_class=100)
    
    # Split into train/test
    train_val, _, test = split_dataset(full_dataset, train_ratio=0.8, val_ratio=0.0)
    
    # Split train into two client datasets
    random.shuffle(train_val)
    mid = len(train_val) // 2
    client1_data = train_val[:mid]
    client2_data = train_val[mid:]
    
    # Save datasets
    save_dataset(client1_data, data_dir / settings.client_1_data_file)
    save_dataset(client2_data, data_dir / settings.client_2_data_file)
    save_dataset(test, data_dir / settings.test_data_file)
    
    print(f"Created datasets:")
    print(f"  Client 1: {len(client1_data)} samples")
    print(f"  Client 2: {len(client2_data)} samples")
    print(f"  Test: {len(test)} samples")


if __name__ == "__main__":
    create_client_datasets()

