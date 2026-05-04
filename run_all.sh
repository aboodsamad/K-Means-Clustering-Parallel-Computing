#!/bin/bash

echo "============================================"
echo "  PARALLEL K-MEANS - ALL IMPLEMENTATIONS"
echo "============================================"
echo ""

# Clear previous results
> results.txt

# Sequential
echo "[1/5] Sequential..."
gcc -o seq sequential.c -lm
./seq
echo ""

# Pthreads
echo "[2/5] Pthreads..."
gcc -o pth pthreads.c -pthread -lm
./pth 2
./pth 4
./pth 8
echo ""

# OpenMP
echo "[3/5] OpenMP..."
gcc -fopenmp -o omp openmp.c -lm
./omp 2
./omp 4
./omp 8
echo ""

# MPI
echo "[4/5] MPI..."
if command -v mpicc &> /dev/null; then
    mpicc -o mpi mpi.c -lm
    echo "Running MPI (2 processes)..."
    mpirun -np 2 ./mpi
    echo "Running MPI (4 processes)..."
    mpirun -np 4 ./mpi
    echo "Running MPI (8 processes)..."
    mpirun -np 8 ./mpi
else
    echo "MPI not installed. Install with: sudo apt-get install mpich"
fi
echo ""

# CUDA
echo "[5/5] CUDA..."
if command -v nvcc &> /dev/null; then
    nvcc -o cuda cuda.cu
    ./cuda
else
    echo "CUDA not installed (nvcc not found)"
    echo "Skipping CUDA test."
fi

echo ""
echo "============================================"
echo "                 RESULTS"
echo "============================================"
echo ""
printf "%-15s %-10s %-10s\n" "Method" "Config" "Time(s)"
echo "--------------------------------------------"
cat results.txt
echo ""
echo "Results saved to results.txt"