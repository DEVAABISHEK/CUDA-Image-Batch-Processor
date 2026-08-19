#!/bin/bash
set -e

echo "Building CUDA Image Processing Application..."
mkdir -p build && cd build
cmake ..
make -j$(nproc)
cd ..

echo "Creating Data Directories..."
mkdir -p data/input
mkdir -p data/output

echo "Executing CUDA Batch Processor..."
./build/cuda_processor --input ./data/input --output ./data/output

echo "Process completed successfully."
