"""Locator module for element finding"""

import logging
import time
from typing import Optional, List, Any, Union
from enum import Enum

logger = logging.getLogger(__name__)


class RecognitionType(Enum):
    TEMPLATE = "template"
    OCR = "ocr"
    YOLO = "yolo"


class BvLocator:
    """Element locator with multiple recognition types"""
    
    def __init__(self, page: "BvPage", recognition_type: RecognitionType, target: Any):
        """
        Initialize locator.
        
        Args:
            page: Parent BvPage instance
            recognition_type: Type of recognition to use
            target: Target to find (template path, text, or class name)
        """
        if page is None:
            raise ValueError("page cannot be None")
        if target is None:
            raise ValueError("target cannot be None")
        
        self._page = page
        self._type = recognition_type
        self._target = target
        self._threshold = 0.8
        self._timeout = 10.0
        self._fuzzy = False
        self._match_mode = None  # None means use default (CCOEFF_NORMED)
        self._mask = None
        
        logger.debug(f"Created locator: type={recognition_type.value}, target={target}")
    
    def with_threshold(self, threshold: float) -> "BvLocator":
        """
        Set matching threshold.
        
        Args:
            threshold: Threshold value (0.0-1.0)
        
        Returns:
            Self for chaining
        """
        if not isinstance(threshold, (int, float)):
            raise TypeError(f"threshold must be numeric, got {type(threshold)}")
        if threshold < 0.0 or threshold > 1.0:
            raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold}")
        
        self._threshold = threshold
        return self
    
    def with_timeout(self, timeout: float) -> "BvLocator":
        """
        Set wait timeout.
        
        Args:
            timeout: Timeout in seconds (must be positive)
        
        Returns:
            Self for chaining
        """
        if not isinstance(timeout, (int, float)):
            raise TypeError(f"timeout must be numeric, got {type(timeout)}")
        if timeout <= 0:
            raise ValueError(f"timeout must be positive, got {timeout}")
        
        self._timeout = timeout
        return self
    
    def with_fuzzy(self, fuzzy: bool = True) -> "BvLocator":
        """
        Enable fuzzy matching for OCR.
        
        Args:
            fuzzy: Enable fuzzy matching
        
        Returns:
            Self for chaining
        """
        self._fuzzy = fuzzy
        return self
    
    def with_match_mode(self, mode: Union[int, "MatchMode"]) -> "BvLocator":
        """
        Set template matching mode.
        
        Args:
            mode: Matching mode (MatchMode enum or cv2.TM_* constant)
                  Available modes:
                  - MatchMode.SQDIFF / cv2.TM_SQDIFF
                  - MatchMode.SQDIFF_NORMED / cv2.TM_SQDIFF_NORMED
                  - MatchMode.CCORR / cv2.TM_CCORR
                  - MatchMode.CCORR_NORMED / cv2.TM_CCORR_NORMED
                  - MatchMode.CCOEFF / cv2.TM_CCOEFF
                  - MatchMode.CCOEFF_NORMED / cv2.TM_CCOEFF_NORMED (default)
        
        Returns:
            Self for chaining
        """
        self._match_mode = mode
        return self
    
    def with_mask(self, mask: Union[str, Any]) -> "BvLocator":
        """
        Set mask for template matching.
        
        Args:
            mask: Mask image path or numpy array (must match template size)
                  Non-zero pixels in mask indicate regions to match.
        
        Returns:
            Self for chaining
        """
        self._mask = mask
        return self
    
    def find(self) -> Optional[dict]:
        """
        Find element on screen.
        
        Returns:
            Match result or None
        """
        try:
            screenshot = self._page.screenshot()
            
            if self._type == RecognitionType.TEMPLATE:
                return self._find_by_template(screenshot)
            elif self._type == RecognitionType.OCR:
                return self._find_by_ocr(screenshot)
            elif self._type == RecognitionType.YOLO:
                return self._find_by_yolo(screenshot)
            
            logger.error(f"Unknown recognition type: {self._type}")
            return None
        
        except Exception as e:
            logger.error(f"Find failed: {e}")
            return None
    
    def find_all(self) -> List[dict]:
        """
        Find all matching elements.
        
        Returns:
            List of match results
        """
        try:
            screenshot = self._page.screenshot()
            
            if self._type == RecognitionType.TEMPLATE:
                return self._find_all_by_template(screenshot)
            elif self._type == RecognitionType.OCR:
                return self._find_all_by_ocr(screenshot)
            elif self._type == RecognitionType.YOLO:
                return self._find_all_by_yolo(screenshot)
            
            return []
        
        except Exception as e:
            logger.error(f"Find all failed: {e}")
            return []
    
    def wait(self, timeout: Optional[float] = None) -> Optional[dict]:
        """
        Wait for element to appear.
        
        Args:
            timeout: Override default timeout
        
        Returns:
            Match result or None if timeout
        """
        timeout = timeout or self._timeout
        start_time = time.time()
        
        logger.debug(f"Waiting for {self._type.value}: {self._target} (timeout={timeout}s)")
        
        while time.time() - start_time < timeout:
            result = self.find()
            if result:
                elapsed = time.time() - start_time
                logger.info(f"Found {self._type.value} after {elapsed:.2f}s")
                return result
            time.sleep(0.1)
        
        logger.warning(f"Timeout waiting for {self._type.value}: {self._target}")
        return None
    
    def exists(self) -> bool:
        """Check if element exists on screen."""
        return self.find() is not None
    
    def click(self, wait: bool = True) -> bool:
        """
        Click on the element.
        
        Args:
            wait: If True, wait for element to appear first
        
        Returns:
            True if click was successful, False otherwise
        """
        try:
            import pyautogui
            
            result = self.wait() if wait else self.find()
            if result is None:
                logger.warning(f"Cannot click: element not found ({self._type.value}: {self._target})")
                return False
            
            x, y = result["center"]
            pyautogui.click(x, y)
            logger.info(f"Clicked at ({x}, {y})")
            return True
        
        except Exception as e:
            logger.error(f"Click failed: {e}")
            return False
    
    def double_click(self, wait: bool = True) -> bool:
        """
        Double-click on the element.
        
        Args:
            wait: If True, wait for element to appear first
        
        Returns:
            True if double-click was successful, False otherwise
        """
        try:
            import pyautogui
            
            result = self.wait() if wait else self.find()
            if result is None:
                logger.warning(f"Cannot double-click: element not found ({self._type.value}: {self._target})")
                return False
            
            x, y = result["center"]
            pyautogui.doubleClick(x, y)
            logger.info(f"Double-clicked at ({x}, {y})")
            return True
        
        except Exception as e:
            logger.error(f"Double-click failed: {e}")
            return False
    
    def right_click(self, wait: bool = True) -> bool:
        """
        Right-click on the element.
        
        Args:
            wait: If True, wait for element to appear first
        
        Returns:
            True if right-click was successful, False otherwise
        """
        try:
            import pyautogui
            
            result = self.wait() if wait else self.find()
            if result is None:
                logger.warning(f"Cannot right-click: element not found ({self._type.value}: {self._target})")
                return False
            
            x, y = result["center"]
            pyautogui.rightClick(x, y)
            logger.info(f"Right-clicked at ({x}, {y})")
            return True
        
        except Exception as e:
            logger.error(f"Right-click failed: {e}")
            return False
    
    def hover(self, wait: bool = True) -> bool:
        """
        Move mouse to hover over the element.
        
        Args:
            wait: If True, wait for element to appear first
        
        Returns:
            True if hover was successful, False otherwise
        """
        try:
            import pyautogui
            
            result = self.wait() if wait else self.find()
            if result is None:
                logger.warning(f"Cannot hover: element not found ({self._type.value}: {self._target})")
                return False
            
            x, y = result["center"]
            pyautogui.moveTo(x, y)
            logger.info(f"Moved to ({x}, {y})")
            return True
        
        except Exception as e:
            logger.error(f"Hover failed: {e}")
            return False
    
    def _find_by_template(self, screenshot) -> Optional[dict]:
        from core.recognition.opencv import template_match
        return template_match(
            screenshot.data,
            self._target,
            self._threshold,
            mode=self._match_mode,
            mask=self._mask
        ) if self._match_mode is not None else template_match(
            screenshot.data,
            self._target,
            self._threshold,
            mask=self._mask
        )
    
    def _find_all_by_template(self, screenshot) -> List[dict]:
        from core.recognition.opencv import template_match_all
        return template_match_all(
            screenshot.data,
            self._target,
            self._threshold,
            mode=self._match_mode,
            mask=self._mask
        ) if self._match_mode is not None else template_match_all(
            screenshot.data,
            self._target,
            self._threshold,
            mask=self._mask
        )
    
    def _find_by_ocr(self, screenshot) -> Optional[dict]:
        from core.recognition.ocr import find_text
        return find_text(screenshot.data, self._target, fuzzy=self._fuzzy)
    
    def _find_all_by_ocr(self, screenshot) -> List[dict]:
        from core.recognition.ocr import find_all_text
        return find_all_text(screenshot.data, self._target, fuzzy=self._fuzzy)
    
    def _find_by_yolo(self, screenshot) -> Optional[dict]:
        from core.recognition.onnx import detect_object
        return detect_object(screenshot.data, self._target, self._threshold)
    
    def _find_all_by_yolo(self, screenshot) -> List[dict]:
        from core.recognition.onnx import detect_all_objects
        detections = detect_all_objects(screenshot.data, self._threshold)
        return [d for d in detections if d["class_name"] == self._target]
