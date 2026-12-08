# C++ CPU deployment

The CLI uses OpenCV for RGB conversion and resizing, and ONNX Runtime for inference. It preserves NHWC layout and the 0–255 float range because the exported model includes its own rescaling layer.

On Linux or WSL2, install CMake, a C++17 compiler and OpenCV development headers. Obtain the matching official ONNX Runtime C/C++ release for your architecture and extract it locally.

```bash
cmake -S cpp -B build -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build
./build/pcb_inspect models/pcb.onnx models/classes.txt data/val/normal/0000.png
```

Train/export the model first. The executable prints class scores and single-call inference latency, excluding model loading and preprocessing. Compare scores against Python on the same image before reporting parity. The Linux x86-64 implementation has been compiled and checked in CI; no embedded hardware performance is claimed.

## Native build verification

The Linux x86-64 C++17 build completed successfully with ONNX Runtime SDK 1.20.1 and OpenCV in [CI run 48159302732](https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions/runs/48159302732). Numerical parity passed on ten synthetic images: all class scores agreed within 0.0001 and all predicted labels matched. Single-call inference latency ranged from 0.963 to 1.022 ms (mean 0.9788 ms approximately). This run used the earlier generator and predicted all ten images as normal; parity is not evidence of classification quality. The updated 90% validation benchmark is a separate experiment. No embedded board deployment has been validated.


### Updated native validation

[Native CI run](https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions/runs/48160668496) passed on the paired synthetic dataset. Python and C++ agreed on all ten predictions and scores within 0.0001. Nine of ten selected inputs were correctly classified (four of five defective, five of five normal). Mean native inference latency was 1.385 ms (range 1.134–1.527 ms) on the Linux CI CPU. This small parity sample is not an independent accuracy benchmark or an embedded hardware measurement.
