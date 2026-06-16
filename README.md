# SynaptiQ: Brain-Inspired Model Optimization

## Overview
SynaptiQ is a research-oriented pipeline designed to bridge the gap between computational neuroscience and efficient AI inference. It explores **Synaptic Pruning** concepts by applying **8-bit Dynamic Quantization** to high-parameter models, facilitating low-latency inference on resource-constrained edge hardware.

## Key Features
- **Biologically Inspired:** Mimics synaptic pruning through dynamic quantization.
- **Hardware-Optimized:** Specifically calibrated for ARM64 (Apple Silicon) architectures.
- **Performance Benchmark:** Provides a direct latency comparison between FP32 (original) and INT8 (optimized) model states.

## Benchmark Metrics
The pipeline benchmarks performance using the `resnet-18` architecture:
- **Quantization Engine:** `qnnpack` (optimized for Apple Silicon).
- **Storage Efficiency:** Achieves theoretical weight reduction of ~4x.
- **Latency Analysis:** CPU-bound inference timing comparisons included.

## Installation & Usage
1. Clone the repository: `git clone https://github.com/bbgmfun/SynaptiQ.git`
2. Create a virtual environment: `python3 -m venv venv && source venv/bin/activate`
3. Install dependencies: `pip install torch torchvision transformers pillow numpy`
4. Run the benchmark: `python3 optimization_benchmark.py`

## License
MIT License.
