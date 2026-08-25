"""Page module for high-level vision API"""

import logging
import time
from typing import Optional
from .image import BvImage
from .locator import BvLocator, RecognitionType

logger = logging.getLogger(__name__)


class BvPage:
    """High-level page API for desktop recognition"""
    
    def __init__(self):
        self._screenshot_cache = None
        self._cache_time = 0
        self._cache_ttl = 0.1
        logger.debug("BvPage initialized")
    
    def screenshot(self, force: bool = False) -> BvImage:
        """
        Capture screen screenshot.
        
        Args:
            force: Force new capture, ignore cache
        
        Returns:
            BvImage instance
        
        Note:
            In headless environments (Docker, SSH without X11, CI/CD), this method
            returns a fallback black image (1920x1080). This is a MOCK behavior.
            For actual screen capture, a display environment is required.
        """
        now = time.time()
        if force or self._screenshot_cache is None or (now - self._cache_time) > self._cache_ttl:
            try:
                import pyautogui
                img = pyautogui.screenshot()
                self._screenshot_cache = BvImage(img)
                self._cache_time = now
                logger.debug(f"Screenshot captured: {img.size}")
            except Exception as e:
                # FALLBACK/MOCK: Headless environment - no display available
                # Returns a black 1920x1080 image as placeholder
                logger.warning(f"Screenshot failed (headless mode), using MOCK fallback: {e}")
                import numpy as np
                self._screenshot_cache = BvImage(np.zeros((1080, 1920, 3), dtype=np.uint8))
                self._cache_time = now
        return self._screenshot_cache
    
    def locator_template(self, template_path: str) -> BvLocator:
        """
        Create template-based locator.
        
        Args:
            template_path: Path to template image file
        
        Returns:
            BvLocator instance
        """
        if not template_path:
            raise ValueError("template_path cannot be empty")
        return BvLocator(self, RecognitionType.TEMPLATE, template_path)
    
    def locator_ocr(self, text: str) -> BvLocator:
        """
        Create OCR-based locator.
        
        Args:
            text: Text to find
        
        Returns:
            BvLocator instance
        """
        if not text:
            raise ValueError("text cannot be empty")
        return BvLocator(self, RecognitionType.OCR, text)
    
    def locator_yolo(self, class_name: str) -> BvLocator:
        """
        Create YOLO-based locator.
        
        Args:
            class_name: Object class name to detect
        
        Returns:
            BvLocator instance
        """
        if not class_name:
            raise ValueError("class_name cannot be empty")
        return BvLocator(self, RecognitionType.YOLO, class_name)
    
    # Aliases for backward compatibility
    locator_by_template = locator_template
    locator_by_text = locator_ocr
    locator_by_yolo = locator_yolo
    locator_text = locator_ocr  # Additional alias
    
    def wait(self, seconds: float):
        """
        Wait for specified seconds.
        
        Args:
            seconds: Time to wait (must be positive)
        """
        if seconds <= 0:
            raise ValueError(f"seconds must be positive, got {seconds}")
        logger.debug(f"Waiting {seconds}s")
        time.sleep(seconds)
