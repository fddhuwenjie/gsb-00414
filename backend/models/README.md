# YOLO Models Directory

Place your ONNX model files here.

## Supported Models

- YOLOv5/v8 exported to ONNX format
- Input shape: [1, 3, 640, 640] (default)

## How to Export

```bash
# YOLOv8 example
pip install ultralytics
yolo export model=yolov8n.pt format=onnx

# Move to this directory
mv yolov8n.onnx backend/models/yolo.onnx
```

## Demo Model

For testing purposes, you can download a pre-trained model:

```bash
# Download YOLOv8n ONNX (6.2MB)
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.onnx -O backend/models/yolo.onnx
```

Note: The demo script (`demo.py`) works without a model file by using mock detection results.
