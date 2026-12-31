#!/bin/bash

# Script to run the EWPS tests using pytest
echo "Running EWPS tests with pytest..."

# Change to test directory
cd "$(dirname "$0")"

# Check if pytest is installed
if ! command -v pytest &> /dev/null; then
    echo "pytest not found. Install the requirements first: pip install -r tests/requirements.txt"
    exit 1
fi

# Run all tests with pytest
pytest -v
