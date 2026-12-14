"""Acoustic domain-generalization experiments."""
import os

# TorchNPU must load after runtime setup.
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
__version__ = '2.5.0'
