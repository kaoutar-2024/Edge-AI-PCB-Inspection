# C++ CPU deployment

The CLI uses OpenCV for RGB conversion and resizing, and ONNX Runtime for inference. It preserves NHWC layout and the 0–255 float range because the exported model includes its own rescaling layer.

On Linux or WSL2, install CMake, a C++17 compiler and OpenCV development headers. Obtain the matching official ONNX Runtime C/C++ release for your architecture and extract it locally.

```bash
cmake -S cpp -B build -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build
./build/pcb_inspect models/pcb.onnx models/classes.txt data/val/normal/0000.png
```

Train/export the model first. The executable prints class scores and single-call inference latency, excluding model loading and preprocessing. Compare scores against Python on the same image before reporting parity. This Linux-oriented implementation has not yet been compiled or benchmarked; no embedded hardware performance is claimed.

## Native build verification

The Linux x86-64 C++17 build completed successfully with ONNX Runtime SDK 1.20.1 and OpenCV in [CI run 48159302732](https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions/runs/48159302732). Numerical parity and inference latency checks are still pending. No embedded board deployment has been validated.
