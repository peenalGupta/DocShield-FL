"""Entry point for FL client."""
import argparse
from backend.fl.client import create_client
from backend.config import settings


def main():
    """Main entry point for FL client."""
    parser = argparse.ArgumentParser(description="FL Client")
    parser.add_argument("--cid", type=str, required=True, help="Client ID")
    parser.add_argument("--data-file", type=str, required=True, help="Data file path")
    parser.add_argument("--model-type", type=str, default="distilbert", help="Model type")
    parser.add_argument("--server-address", type=str, default="localhost:8080", help="FL server address")
    
    args = parser.parse_args()
    
    create_client(
        cid=args.cid,
        data_file=args.data_file,
        model_type=args.model_type,
        server_address=args.server_address,
    )


if __name__ == "__main__":
    main()

