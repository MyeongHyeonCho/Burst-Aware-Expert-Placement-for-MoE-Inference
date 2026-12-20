#!/usr/bin/env bash
# Keep BLAS settings consistent across placement runs.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
unset PYTHONOPTIMIZE
