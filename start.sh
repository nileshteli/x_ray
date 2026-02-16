#!/bin/bash

echo "Starting AI X-Ray Analyzer..."
echo "Installing dependencies..."
pip install -r requirements.txt

echo "Starting Flask server..."
python app.py
