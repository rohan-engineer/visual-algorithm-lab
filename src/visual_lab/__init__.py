"""Visual Algorithm Lab: reproducible image quantization and transit routing experiments."""

from .quantization import QuantizationResult, benchmark_quantizers, make_synthetic_scene
from .routing import RouteResult, benchmark_routing, build_city_network

__all__ = [
    "QuantizationResult",
    "RouteResult",
    "benchmark_quantizers",
    "benchmark_routing",
    "build_city_network",
    "make_synthetic_scene",
]
