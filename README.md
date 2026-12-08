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

A dataset and trained weights are not included. Training, export and inference have not yet been verified end to end. Classification is not defect localization. C++/OpenCV integration and industrial edge hardware deployment are future work. Model scores are not calibrated probabilities.

## Optional synthetic smoke test

In a clean checkout with no existing dataset, run `python generate_demo_data.py` before `python train.py`. The generator creates 260 toy images. Do not run it over a real dataset. See [dataset provenance](docs/dataset.md). No trained weights or measured accuracy are published yet.
