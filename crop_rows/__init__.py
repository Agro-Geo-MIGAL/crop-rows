"""Crop-row geometry recovery from a UAV RGB image."""

import os

# One compute thread per process. Image-level parallelism is in the runner.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

__version__ = "0.1.0"
