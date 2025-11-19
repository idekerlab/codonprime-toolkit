#!/bin/bash

# Setup and run script for CodonPrime
echo "🚀 Setting up CodonPrime test environment..."

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install -r requirements.txt

# Run the test script
echo "🧬 Running CodonPrime tests..."
python generate_test_data.py

# Copy results to output directory
echo "📄 Copying results..."
cp sample_data.json ../../output/

echo "✅ Done! Check ../../output/sample_data.json for results"
echo "🔧 To clean up: rm -rf venv"
