# Edge AI PCB Inspection

PCB image classification and local ONNX inference prototype.

## Architecture

```mermaid
flowchart LR
 A[Labeled images] --> B[Training]
 B --> C[ONNX]
 C --> D[Local inference]
```

## Status

Initial design. Implementation and validation are pending. No industrial hardware deployment is claimed.
