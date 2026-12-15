"""Build sparse, spatially pooled observation inputs without running the DiT."""

from .bank import ObservationMemoryBank
from .builder import MemoryInput, build_observation_memory
from .compression import compress_spatial, spatial_kernel
from .selection import select_memory

__all__ = [
    "MemoryInput",
    "ObservationMemoryBank",
    "build_observation_memory",
    "compress_spatial",
    "select_memory",
    "spatial_kernel",
]
