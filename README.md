<h1 align="center">Edge AI PCB Inspection</h1>
<p align="center"><strong>Portable computer vision for synthetic PCB classification</strong></p>
<p align="center">TensorFlow · ONNX Runtime · OpenCV · C++17</p>
<p align="center"><a href="https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions/runs/48156664748"><img alt="Verified workflow" src="https://img.shields.io/badge/verified%20workflow-passed-brightgreen"></a> <a href="https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions"><img alt="CI" src="https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions/workflows/checks.yml/badge.svg"></a> <img alt="Scope" src="https://img.shields.io/badge/scope-software%20prototype-blue"></p>

## Highlights

- Reproducible synthetic image generator
- CNN training and ONNX export
- Python CPU inference and evaluation plots
- C++ inference prototype

## Visual overview

![Architecture](docs/pipeline.svg)

![Illustrative animation](docs/demo-cycle.svg)

[Verified test results](https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions/runs/48156664748) · [Demo export workflow](https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions/runs/48157199277) · [Validation scope and limitations](docs/validation.md)

The permanent GIF and MP4 below are generated software demonstrations; actual browser captures are provided separately.

## Generated demonstration and synthetic validation

![Synthetic PCB inference demonstration](docs/media/demo.gif)

[MP4 demonstration](docs/media/demo.mp4) · [Raw evaluation](docs/media/evaluation.json)

![Synthetic validation examples](docs/media/dataset_preview.png)

![Confusion matrix](docs/media/confusion_matrix.png)

| Metric | Initial baseline | Updated synthetic benchmark |
|---|---:|---:|
| Accuracy | 50% | 90% |
| Macro precision | 25% | 90.72% |
| Macro recall | 50% | 90% |
| Macro F1 | 33.33% | 89.96% |
| Defect recall | 0% | 83.33% |

The updated benchmark correctly classified 54 of 60 synthetic validation images, including 25 of 30 defective examples. The generator changed between experiments, so these are not controlled comparisons on an identical dataset. No independent industrial test set has been evaluated. [Verified training and capture run](https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions/runs/48159499401).

## Actual browser captures

![Normal input example](docs/media/pcb-ui-normal.png)

![Defective input example](docs/media/pcb-ui-defect.png)

Captured from the running Streamlit application with ONNX inference. Captions refer to input labels, not guaranteed predictions.

## Project details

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

A dataset and trained weights are not included. Synthetic training, export and Python evaluation passed in GitHub Actions. Classification is not defect localization. The C++ CLI compiled and passed numerical parity checks on an earlier synthetic dataset; embedded hardware deployment remains unverified. Model scores are not calibrated probabilities.

## Optional synthetic smoke test

In a clean checkout with no existing dataset, run `python generate_demo_data.py` before `python train.py`. The generator creates 260 toy images. Do not run it over a real dataset. See [dataset provenance](docs/dataset.md). The successful workflow exports weights and evaluation metrics as artifacts.

## Local inference and evaluation

![Inspection pipeline](docs/pipeline.svg)

OpenCV resizes RGB inputs to 96 × 96. ONNX Runtime executes the exported model on CPU. The Streamlit interface displays the input, predicted class and class scores.

After training, run `python evaluate.py` to produce `results/evaluation.json` containing precision, recall, F1 and a confusion matrix for the validation split. Run `python -m unittest discover -s tests -v` to check the demo generator. These commands passed in the GitHub Actions environment. Synthetic validation is only a smoke test, not industrial performance evidence.

## C++ edge inference

A Linux-oriented C++17 CLI is available in `cpp/`. It uses OpenCV and ONNX Runtime with the same NHWC input layout and pixel range as the Python model. See [build and deployment instructions](docs/cpp-deployment.md). [Native CI](https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions/runs/48159302732) verified compilation and ten-image numerical parity on the earlier synthetic dataset, with approximately 0.979 ms mean inference latency on Linux x86-64. All ten predictions were normal; this measures implementation agreement, not classification accuracy. The updated dataset was subsequently checked successfully (see below).

## Automated checks

[View GitHub Actions runs](https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions). The workflow performs selected prototype checks; a successful run does not establish full runtime integration or hardware validation.

## Animated concept demonstration

![Concept demonstration](docs/demo-cycle.svg)

This animation explains the intended workflow; it is not a runtime recording. Some viewers may display a static frame.


### Updated native validation

[Native CI run](https://github.com/kaoutar-2024/Edge-AI-PCB-Inspection/actions/runs/48160668496) passed on the paired synthetic dataset. Python and C++ agreed on all ten predictions and scores within 0.0001. Nine of ten selected inputs were correctly classified (four of five defective, five of five normal). Mean native inference latency was 1.385 ms (range 1.134–1.527 ms) on the Linux CI CPU. This small parity sample is not an independent accuracy benchmark or an embedded hardware measurement.
