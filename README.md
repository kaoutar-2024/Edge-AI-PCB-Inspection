# Edge AI PCB Inspection

A compact image classification pipeline for PCB inspection. The project explores training a convolutional network and exporting it to ONNX for local CPU inference.

## Architecture
```mermaid
flowchart LR
 A[PCB image folders] --> B[TensorFlow CNN]
 B --> C[ONNX export]
 C --> D[ONNX Runtime]
 E[Uploaded image] --> D
 D --> F[Streamlit prediction]
```

## Setup

Use Python 3.10 or 3.11 in a virtual environment and install `requirements.txt`.

Prepare a licensed labeled dataset with separate training and validation images:
```
data/
  train/
    normal/
    defect/
  val/
    normal/
    defect/
```
Keep class names identical across splits and avoid duplicate images. Record dataset provenance and license before publishing results.

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

The training script creates `models/pcb.onnx` and a class label file. The interface accepts an image and displays the predicted class and model score.

## Files

- `train.py`: image loading, CNN training and ONNX export.
- `app.py`: local inference interface.
- `requirements.txt`: runtime and training dependencies.

## Validation and scope

A dataset and trained weights are not included. Training, export and inference have not yet been verified end to end. Classification is not defect localization. C++ integration and industrial edge hardware deployment are future work. Model scores are not calibrated probabilities.

## Optional synthetic smoke test

In a clean checkout with no existing dataset, run `python generate_demo_data.py` before `python train.py`. The generator creates 260 toy images. Do not run it over a real dataset. See [dataset provenance](docs/dataset.md). No trained weights or measured accuracy are published yet.

## Local inference and evaluation

![Inspection pipeline](docs/pipeline.svg)

OpenCV resizes RGB inputs to 96 × 96. ONNX Runtime executes the exported model on CPU. The Streamlit interface displays the input, predicted class and class scores.

After training, run `python evaluate.py` to produce `results/evaluation.json` containing precision, recall, F1 and a confusion matrix for the validation split. Run `python -m unittest discover -s tests -v` to check the demo generator. These commands have not yet been executed in the target environment. Synthetic validation is only a smoke test, not industrial performance evidence.

## C++ edge inference

A Linux-oriented C++17 CLI is available in `cpp/`. It uses OpenCV and ONNX Runtime with the same NHWC input layout and pixel range as the Python model. See [build and deployment instructions](docs/cpp-deployment.md). Compilation, numerical parity and latency measurements remain pending.

## Automated checks

[View GitHub Actions runs](https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions). The workflow performs selected prototype checks; a successful run does not establish full runtime integration or hardware validation.

## Animated concept demonstration

![Concept demonstration](docs/demo-cycle.svg)

This animation explains the intended workflow; it is not a runtime recording. Some viewers may display a static frame.
