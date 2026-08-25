"""ONNX-based YOLO object detection"""

import logging
import os
import numpy as np
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

_models: Dict[str, "YOLODetector"] = {}

# COCO 80 classes
COCO_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite", 34: "baseball bat",
    35: "baseball glove", 36: "skateboard", 37: "surfboard", 38: "tennis racket",
    39: "bottle", 40: "wine glass", 41: "cup", 42: "fork", 43: "knife",
    44: "spoon", 45: "bowl", 46: "banana", 47: "apple", 48: "sandwich",
    49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza",
    54: "donut", 55: "cake", 56: "chair", 57: "couch", 58: "potted plant",
    59: "bed", 60: "dining table", 61: "toilet", 62: "tv", 63: "laptop",
    64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave",
    69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator", 73: "book",
    74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier",
    79: "toothbrush"
}


def _validate_image(image: np.ndarray, func_name: str) -> bool:
    """Validate image input"""
    if image is None:
        logger.error(f"{func_name}: image is None")
        return False
    if not isinstance(image, np.ndarray):
        logger.error(f"{func_name}: image must be numpy.ndarray, got {type(image)}")
        return False
    if image.size == 0:
        logger.error(f"{func_name}: image is empty")
        return False
    if len(image.shape) != 3:
        logger.error(f"{func_name}: image must be 3D array (H, W, C), got shape {image.shape}")
        return False
    return True


def _validate_threshold(value: float, name: str, func_name: str) -> bool:
    """Validate threshold parameter"""
    if not isinstance(value, (int, float)):
        logger.error(f"{func_name}: {name} must be numeric, got {type(value)}")
        return False
    if value < 0.0 or value > 1.0:
        logger.error(f"{func_name}: {name} must be between 0.0 and 1.0, got {value}")
        return False
    return True


class YOLODetector:
    """YOLO model wrapper using ONNX Runtime"""
    
    def __init__(self, model_path: str, class_names: List[str] = None):
        """
        Initialize YOLO detector.
        
        Args:
            model_path: Path to ONNX model file
            class_names: List of class names for detection
        
        Raises:
            FileNotFoundError: If model file doesn't exist
            RuntimeError: If model loading fails
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(model_path)
            self.input_name = self.session.get_inputs()[0].name
            self.input_shape = self.session.get_inputs()[0].shape
            self.class_names = class_names or []
            logger.info(f"Loaded YOLO model: {model_path}, input shape: {self.input_shape}")
        except ImportError as e:
            raise RuntimeError(f"ONNX Runtime not available: {e}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
    
    def detect(self, image: np.ndarray, conf_thresh: float = 0.5, iou_thresh: float = 0.45) -> List[dict]:
        """
        Run detection on image.
        
        Args:
            image: Input image as numpy array (H, W, C)
            conf_thresh: Confidence threshold (0.0-1.0)
            iou_thresh: IoU threshold for NMS (0.0-1.0)
        
        Returns:
            List of detection results
        """
        if not _validate_image(image, "YOLODetector.detect"):
            return []
        if not _validate_threshold(conf_thresh, "conf_thresh", "YOLODetector.detect"):
            return []
        if not _validate_threshold(iou_thresh, "iou_thresh", "YOLODetector.detect"):
            return []
        
        try:
            input_tensor = self._preprocess(image)
            outputs = self.session.run(None, {self.input_name: input_tensor})
            detections = self._postprocess(outputs[0], image.shape, conf_thresh, iou_thresh)
            logger.debug(f"Detected {len(detections)} objects")
            return detections
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return []
    
    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for YOLO"""
        import cv2
        
        # Convert RGBA to RGB if needed
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        h, w = self.input_shape[2:4]
        resized = cv2.resize(image, (w, h))
        normalized = resized.astype(np.float32) / 255.0
        transposed = np.transpose(normalized, (2, 0, 1))
        return np.expand_dims(transposed, axis=0)
    
    def _postprocess(self, output: np.ndarray, orig_shape: tuple, 
                     conf_thresh: float, iou_thresh: float) -> List[dict]:
        """Postprocess YOLO output (supports YOLOv8 format)"""
        detections = []
        orig_h, orig_w = orig_shape[:2]
        input_h, input_w = self.input_shape[2:4]
        
        # YOLOv8 output shape: (1, 84, 8400) -> transpose to (8400, 84)
        predictions = output[0]
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T
        
        for detection in predictions:
            # YOLOv8: [cx, cy, w, h, class_scores...]
            scores = detection[4:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            
            if confidence < conf_thresh:
                continue
            
            cx, cy, w, h = detection[:4]
            # Scale to original image size
            x = int((cx - w / 2) * orig_w / input_w)
            y = int((cy - h / 2) * orig_h / input_h)
            w = int(w * orig_w / input_w)
            h = int(h * orig_h / input_h)
            
            # Clamp to image bounds
            x = max(0, x)
            y = max(0, y)
            w = min(w, orig_w - x)
            h = min(h, orig_h - y)
            
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else COCO_CLASSES.get(class_id, str(class_id))
            detections.append({
                "class_id": int(class_id),
                "class_name": class_name,
                "confidence": float(confidence),
                "x": x, "y": y, "width": w, "height": h,
                "center": (x + w // 2, y + h // 2)
            })
        
        return self._nms(detections, iou_thresh)
    
    def _nms(self, detections: List[dict], iou_thresh: float) -> List[dict]:
        """Non-maximum suppression"""
        if not detections:
            return []
        
        detections = sorted(detections, key=lambda x: x["confidence"], reverse=True)
        filtered = []
        
        for det in detections:
            overlap = False
            for kept in filtered:
                if self._iou(det, kept) > iou_thresh:
                    overlap = True
                    break
            if not overlap:
                filtered.append(det)
        
        return filtered
    
    def _iou(self, a: dict, b: dict) -> float:
        x1 = max(a["x"], b["x"])
        y1 = max(a["y"], b["y"])
        x2 = min(a["x"] + a["width"], b["x"] + b["width"])
        y2 = min(a["y"] + a["height"], b["y"] + b["height"])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area_a = a["width"] * a["height"]
        area_b = b["width"] * b["height"]
        union = area_a + area_b - intersection
        
        return intersection / union if union > 0 else 0.0


def load_model(model_path: str, class_names: List[str] = None) -> Optional[YOLODetector]:
    """
    Load or get cached YOLO model.
    
    Args:
        model_path: Path to ONNX model file
        class_names: List of class names
    
    Returns:
        YOLODetector instance or None on failure
    """
    if model_path in _models:
        logger.debug(f"Using cached model: {model_path}")
        return _models[model_path]
    
    try:
        detector = YOLODetector(model_path, class_names)
        _models[model_path] = detector
        return detector
    except Exception as e:
        logger.error(f"Failed to load model {model_path}: {e}")
        return None


def detect_object(image: np.ndarray, class_name: str, threshold: float = 0.5,
                  model_path: str = "models/yolo.onnx") -> Optional[dict]:
    """
    Detect specific object class.
    
    Args:
        image: Input image as numpy array
        class_name: Target class name to detect
        threshold: Confidence threshold
        model_path: Path to YOLO model
    
    Returns:
        First matching detection or None
    """
    if not class_name or not isinstance(class_name, str):
        logger.error(f"detect_object: invalid class_name '{class_name}'")
        return None
    
    detector = load_model(model_path)
    if detector is None:
        return None
    
    detections = detector.detect(image, threshold)
    for det in detections:
        if det["class_name"] == class_name:
            logger.info(f"Found object '{class_name}' with confidence {det['confidence']:.3f}")
            return det
    
    logger.debug(f"Object '{class_name}' not found")
    return None


def detect_all_objects(image: np.ndarray, threshold: float = 0.5,
                       model_path: str = "models/yolo.onnx") -> List[dict]:
    """
    Detect all objects in image.
    
    Args:
        image: Input image as numpy array
        threshold: Confidence threshold
        model_path: Path to YOLO model
    
    Returns:
        List of all detections
    """
    detector = load_model(model_path)
    if detector is None:
        return []
    
    return detector.detect(image, threshold)
