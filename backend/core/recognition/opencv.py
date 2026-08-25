"""OpenCV-based template matching"""

import logging
import os
import cv2
import numpy as np
from typing import Optional, List, Union
from enum import IntEnum

logger = logging.getLogger(__name__)


class MatchMode(IntEnum):
    """Template matching modes (maps to OpenCV constants)"""
    SQDIFF = cv2.TM_SQDIFF
    SQDIFF_NORMED = cv2.TM_SQDIFF_NORMED
    CCORR = cv2.TM_CCORR
    CCORR_NORMED = cv2.TM_CCORR_NORMED
    CCOEFF = cv2.TM_CCOEFF
    CCOEFF_NORMED = cv2.TM_CCOEFF_NORMED


# Modes where minimum value is the best match
_MIN_MODES = {MatchMode.SQDIFF, MatchMode.SQDIFF_NORMED}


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
    return True


def _validate_threshold(threshold: float, func_name: str) -> bool:
    """Validate threshold parameter"""
    if not isinstance(threshold, (int, float)):
        logger.error(f"{func_name}: threshold must be numeric, got {type(threshold)}")
        return False
    if threshold < 0.0 or threshold > 1.0:
        logger.error(f"{func_name}: threshold must be between 0.0 and 1.0, got {threshold}")
        return False
    return True


def _load_template(template_path: str, func_name: str) -> Optional[np.ndarray]:
    """Load and validate template image"""
    if not template_path or not isinstance(template_path, str):
        logger.error(f"{func_name}: invalid template path")
        return None
    if not os.path.exists(template_path):
        logger.error(f"{func_name}: template file not found: {template_path}")
        return None
    
    template = cv2.imread(template_path)
    if template is None:
        logger.error(f"{func_name}: failed to load template: {template_path}")
        return None
    
    logger.debug(f"Loaded template: {template_path} ({template.shape})")
    return template


def _load_mask(mask: Optional[Union[str, np.ndarray]], template_shape: tuple, func_name: str) -> Optional[np.ndarray]:
    """Load and validate mask image"""
    if mask is None:
        return None
    
    if isinstance(mask, str):
        if not os.path.exists(mask):
            logger.error(f"{func_name}: mask file not found: {mask}")
            return None
        mask_img = cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            logger.error(f"{func_name}: failed to load mask: {mask}")
            return None
    elif isinstance(mask, np.ndarray):
        if len(mask.shape) == 3:
            mask_img = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        else:
            mask_img = mask
    else:
        logger.error(f"{func_name}: mask must be path or numpy array, got {type(mask)}")
        return None
    
    # Validate mask dimensions match template
    if mask_img.shape[:2] != template_shape[:2]:
        logger.error(f"{func_name}: mask shape {mask_img.shape[:2]} doesn't match template shape {template_shape[:2]}")
        return None
    
    logger.debug(f"Loaded mask with shape {mask_img.shape}")
    return mask_img


def _validate_match_mode(mode: Union[int, MatchMode], func_name: str) -> bool:
    """Validate match mode parameter"""
    valid_modes = {m.value for m in MatchMode}
    mode_val = mode.value if isinstance(mode, MatchMode) else mode
    if mode_val not in valid_modes:
        logger.error(f"{func_name}: invalid match mode {mode}, must be one of {list(MatchMode)}")
        return False
    return True


def template_match(
    image: np.ndarray,
    template_path: str,
    threshold: float = 0.8,
    mode: Union[int, MatchMode] = MatchMode.CCOEFF_NORMED,
    mask: Optional[Union[str, np.ndarray]] = None
) -> Optional[dict]:
    """
    Single template matching.
    
    Args:
        image: Source image as numpy array
        template_path: Path to template image file
        threshold: Matching threshold (0.0-1.0)
        mode: Matching mode (MatchMode enum or cv2.TM_* constant)
        mask: Optional mask image (path or numpy array), must match template size
    
    Returns:
        Match result with position and confidence, or None
    """
    if not _validate_image(image, "template_match"):
        return None
    if not _validate_threshold(threshold, "template_match"):
        return None
    if not _validate_match_mode(mode, "template_match"):
        return None
    
    template = _load_template(template_path, "template_match")
    if template is None:
        return None
    
    mask_img = _load_mask(mask, template.shape, "template_match")
    if mask is not None and mask_img is None:
        return None
    
    try:
        if len(image.shape) == 3:
            image_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        else:
            image_gray = image
            template_gray = template
        
        mode_val = mode.value if isinstance(mode, MatchMode) else mode
        
        # Note: mask only works with TM_SQDIFF and TM_CCORR_NORMED in OpenCV
        if mask_img is not None:
            result = cv2.matchTemplate(image_gray, template_gray, mode_val, mask=mask_img)
        else:
            result = cv2.matchTemplate(image_gray, template_gray, mode_val)
        
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        
        # For SQDIFF methods, minimum value is best match
        is_min_mode = mode_val in {m.value for m in _MIN_MODES}
        if is_min_mode:
            best_val = 1.0 - min_val if mode_val == MatchMode.SQDIFF_NORMED.value else min_val
            best_loc = min_loc
            # For SQDIFF_NORMED, lower is better, so we invert for threshold comparison
            confidence = 1.0 - min_val if mode_val == MatchMode.SQDIFF_NORMED.value else (1.0 / (1.0 + min_val))
        else:
            best_val = max_val
            best_loc = max_loc
            confidence = max_val
        
        logger.debug(f"Template match confidence: {confidence:.3f} (threshold: {threshold}, mode: {mode})")
        
        if confidence >= threshold:
            h, w = template_gray.shape[:2]
            match_result = {
                "x": best_loc[0],
                "y": best_loc[1],
                "width": w,
                "height": h,
                "confidence": float(confidence),
                "center": (best_loc[0] + w // 2, best_loc[1] + h // 2)
            }
            logger.info(f"Template matched at ({best_loc[0]}, {best_loc[1]}) with confidence {confidence:.3f}")
            return match_result
        
        logger.debug("No match found above threshold")
        return None
    
    except Exception as e:
        logger.error(f"Template matching failed: {e}")
        return None


def template_match_all(
    image: np.ndarray,
    template_path: str,
    threshold: float = 0.8,
    mode: Union[int, MatchMode] = MatchMode.CCOEFF_NORMED,
    mask: Optional[Union[str, np.ndarray]] = None
) -> List[dict]:
    """
    Multi-template matching with NMS.
    
    Args:
        image: Source image as numpy array
        template_path: Path to template image file
        threshold: Matching threshold (0.0-1.0)
        mode: Matching mode (MatchMode enum or cv2.TM_* constant)
        mask: Optional mask image (path or numpy array), must match template size
    
    Returns:
        List of match results
    """
    if not _validate_image(image, "template_match_all"):
        return []
    if not _validate_threshold(threshold, "template_match_all"):
        return []
    if not _validate_match_mode(mode, "template_match_all"):
        return []
    
    template = _load_template(template_path, "template_match_all")
    if template is None:
        return []
    
    mask_img = _load_mask(mask, template.shape, "template_match_all")
    if mask is not None and mask_img is None:
        return []
    
    try:
        if len(image.shape) == 3:
            image_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        else:
            image_gray = image
            template_gray = template
        
        mode_val = mode.value if isinstance(mode, MatchMode) else mode
        
        if mask_img is not None:
            result = cv2.matchTemplate(image_gray, template_gray, mode_val, mask=mask_img)
        else:
            result = cv2.matchTemplate(image_gray, template_gray, mode_val)
        
        is_min_mode = mode_val in {m.value for m in _MIN_MODES}
        
        # For SQDIFF methods, we need to find locations below threshold (inverted)
        if is_min_mode:
            if mode_val == MatchMode.SQDIFF_NORMED.value:
                # Convert to confidence-like metric (1 - value)
                confidence_map = 1.0 - result
                locations = np.where(confidence_map >= threshold)
            else:
                # For non-normalized SQDIFF, lower is better
                inv_threshold = 1.0 / threshold - 1.0 if threshold > 0 else float('inf')
                locations = np.where(result <= inv_threshold)
        else:
            locations = np.where(result >= threshold)
        
        h, w = template_gray.shape[:2]
        matches = []
        for pt in zip(*locations[::-1]):
            if is_min_mode:
                if mode_val == MatchMode.SQDIFF_NORMED.value:
                    confidence = 1.0 - result[pt[1], pt[0]]
                else:
                    confidence = 1.0 / (1.0 + result[pt[1], pt[0]])
            else:
                confidence = float(result[pt[1], pt[0]])
            
            matches.append({
                "x": pt[0],
                "y": pt[1],
                "width": w,
                "height": h,
                "confidence": confidence,
                "center": (pt[0] + w // 2, pt[1] + h // 2)
            })
        
        filtered = _nms_filter(matches)
        logger.info(f"Found {len(filtered)} matches (before NMS: {len(matches)})")
        return filtered
    
    except Exception as e:
        logger.error(f"Multi-template matching failed: {e}")
        return []


def _nms_filter(matches: List[dict], overlap_thresh: float = 0.5) -> List[dict]:
    """Non-maximum suppression for overlapping matches"""
    if not matches:
        return []
    
    matches = sorted(matches, key=lambda x: x["confidence"], reverse=True)
    filtered = []
    
    for match in matches:
        overlap = False
        for kept in filtered:
            if _iou(match, kept) > overlap_thresh:
                overlap = True
                break
        if not overlap:
            filtered.append(match)
    
    return filtered


def _iou(a: dict, b: dict) -> float:
    """Calculate intersection over union"""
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
