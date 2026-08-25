"""OCR recognition using PaddleOCR"""

import logging
import numpy as np
from typing import Optional, List

logger = logging.getLogger(__name__)

_ocr_engine = None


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
    if len(image.shape) < 2:
        logger.error(f"{func_name}: invalid image shape {image.shape}")
        return False
    return True


def _validate_roi(roi: tuple, image_shape: tuple, func_name: str) -> bool:
    """Validate ROI parameters"""
    if roi is None:
        return True
    if len(roi) != 4:
        logger.error(f"{func_name}: ROI must have 4 values (x, y, w, h), got {len(roi)}")
        return False
    x, y, w, h = roi
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        logger.error(f"{func_name}: invalid ROI values x={x}, y={y}, w={w}, h={h}")
        return False
    img_h, img_w = image_shape[:2]
    if x + w > img_w or y + h > img_h:
        logger.error(f"{func_name}: ROI exceeds image bounds")
        return False
    return True


def get_ocr_engine():
    """Get or create OCR engine singleton"""
    global _ocr_engine
    if _ocr_engine is None:
        try:
            from paddleocr import PaddleOCR
            import logging as _logging
            # Suppress PaddleOCR logs
            _logging.getLogger('ppocr').setLevel(_logging.WARNING)
            _ocr_engine = PaddleOCR(use_angle_cls=True, lang='ch')
            logger.info("PaddleOCR engine initialized successfully")
        except ImportError as e:
            logger.error(f"Failed to import PaddleOCR: {e}")
            _ocr_engine = None
        except Exception as e:
            logger.error(f"Failed to initialize PaddleOCR: {e}")
            _ocr_engine = None
    return _ocr_engine


def recognize_text(image: np.ndarray, roi: Optional[tuple] = None) -> List[dict]:
    """
    Recognize all text in image.
    
    Args:
        image: Input image as numpy array (RGB or BGR)
        roi: Optional region of interest (x, y, width, height)
    
    Returns:
        List of detected text with position and confidence
    """
    if not _validate_image(image, "recognize_text"):
        return []
    if not _validate_roi(roi, image.shape, "recognize_text"):
        return []
    
    ocr = get_ocr_engine()
    if ocr is None:
        logger.warning("OCR engine not available, returning empty result")
        return []
    
    try:
        if roi:
            x, y, w, h = roi
            image = image[y:y+h, x:x+w]
            logger.debug(f"Applied ROI: x={x}, y={y}, w={w}, h={h}")
        
        # Convert RGBA to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 4:
            import cv2
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        result = ocr.ocr(image)
        if not result:
            logger.debug("No text detected in image")
            return []
        
        texts = []
        # Handle new PaddleOCR format (OCRResult objects)
        for page_result in result:
            # New format: dict with 'rec_texts', 'rec_scores', 'rec_polys'
            if hasattr(page_result, 'get') or isinstance(page_result, dict):
                rec_texts = page_result.get('rec_texts', [])
                rec_scores = page_result.get('rec_scores', [])
                rec_polys = page_result.get('rec_polys', [])
                
                for i, text in enumerate(rec_texts):
                    score = rec_scores[i] if i < len(rec_scores) else 0.0
                    poly = rec_polys[i] if i < len(rec_polys) else None
                    
                    if poly is not None:
                        x_coords = [p[0] for p in poly]
                        y_coords = [p[1] for p in poly]
                        texts.append({
                            "text": text,
                            "confidence": float(score),
                            "x": int(min(x_coords)),
                            "y": int(min(y_coords)),
                            "width": int(max(x_coords) - min(x_coords)),
                            "height": int(max(y_coords) - min(y_coords)),
                            "box": poly.tolist() if hasattr(poly, 'tolist') else poly
                        })
            # Old format: list of [box, (text, confidence)]
            elif isinstance(page_result, list):
                for line in page_result:
                    if line is None:
                        continue
                    box, (text, confidence) = line
                    x_coords = [p[0] for p in box]
                    y_coords = [p[1] for p in box]
                    texts.append({
                        "text": text,
                        "confidence": confidence,
                        "x": int(min(x_coords)),
                        "y": int(min(y_coords)),
                        "width": int(max(x_coords) - min(x_coords)),
                        "height": int(max(y_coords) - min(y_coords)),
                        "box": box
                    })
        
        logger.debug(f"Detected {len(texts)} text regions")
        return texts
    
    except Exception as e:
        logger.error(f"OCR recognition failed: {e}")
        return []


def find_text(image: np.ndarray, target: str, fuzzy: bool = False) -> Optional[dict]:
    """
    Find specific text in image.
    
    Args:
        image: Input image as numpy array
        target: Text string to find
        fuzzy: If True, use partial matching
    
    Returns:
        First matching text result or None
    """
    if not target or not isinstance(target, str):
        logger.error(f"find_text: invalid target '{target}'")
        return None
    
    texts = recognize_text(image)
    
    for item in texts:
        if fuzzy:
            if target.lower() in item["text"].lower():
                logger.debug(f"Found text (fuzzy): '{item['text']}' matches '{target}'")
                return item
        else:
            if target == item["text"]:
                logger.debug(f"Found text (exact): '{target}'")
                return item
    
    logger.debug(f"Text not found: '{target}'")
    return None


def find_all_text(image: np.ndarray, target: str, fuzzy: bool = False) -> List[dict]:
    """
    Find all matching text in image.
    
    Args:
        image: Input image as numpy array
        target: Text string to find
        fuzzy: If True, use partial matching
    
    Returns:
        List of all matching text results
    """
    if not target or not isinstance(target, str):
        logger.error(f"find_all_text: invalid target '{target}'")
        return []
    
    texts = recognize_text(image)
    results = []
    
    for item in texts:
        if fuzzy:
            if target.lower() in item["text"].lower():
                results.append(item)
        else:
            if target == item["text"]:
                results.append(item)
    
    logger.debug(f"Found {len(results)} matches for '{target}'")
    return results
