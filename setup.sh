#!/bin/bash

# Setup script for HackSecureDoc-FL

set -e

echo "Setting up HackSecureDoc-FL..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
if [[ "$python_version" != "3.10" && "$python_version" != "3.11" ]]; then
    echo "Warning: Python 3.10 or 3.11 is recommended. Found: $python_version"
fi

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install Python dependencies
echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Install frontend dependencies
echo "Installing frontend dependencies..."
cd frontend
npm install
cd ..

# Generate synthetic data
echo "Generating synthetic datasets..."
python -m backend.ml.data

echo "Setup complete!"
echo ""
echo "To start the application:"
echo "  1. Activate virtual environment: source venv/bin/activate"
echo "  2. Start backend: python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000"
echo "  3. Start frontend: cd frontend && npm run dev"
echo ""
echo "Or use Docker Compose:"
echo "  docker-compose up --build"

