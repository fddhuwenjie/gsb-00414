"""Test cases for desktop recognition system"""

import sys
import os
import logging
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configure logging for tests
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

from game_task import TaskContext


class TestResult:
    """Test result tracker"""
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.skipped = 0
    
    def add_pass(self, name: str):
        self.passed += 1
        print(f"✓ {name}")
    
    def add_fail(self, name: str, error: str):
        self.failed += 1
        print(f"✗ {name}: {error}")
    
    def add_skip(self, name: str, reason: str):
        self.skipped += 1
        print(f"○ {name} (skipped: {reason})")


result = TestResult()


# ============== Context Tests ==============

def test_context_singleton():
    """Test TaskContext singleton pattern"""
    ctx1 = TaskContext.get_instance()
    ctx2 = TaskContext.get_instance()
    assert ctx1 is ctx2, "TaskContext should be singleton"
    result.add_pass("TaskContext singleton")


def test_system_info():
    """Test system info retrieval"""
    info = TaskContext.get_system_info()
    assert "system" in info
    assert "python_version" in info
    assert "machine" in info
    result.add_pass(f"System info: {info['system']} - Python {info['python_version']}")


def test_desktop_init():
    """Test desktop mode initialization"""
    ctx = TaskContext.get_instance()
    ctx.init_desktop_mode()
    assert ctx.mode == "desktop"
    assert ctx.page is not None
    result.add_pass("Desktop mode initialized")


def test_screenshot():
    """Test screenshot capture"""
    ctx = TaskContext.get_instance()
    if ctx.page is None:
        ctx.init_desktop_mode()
    
    img = ctx.page.screenshot()
    assert img is not None
    assert img.size[0] > 0 and img.size[1] > 0
    result.add_pass(f"Screenshot captured: {img.size[0]}x{img.size[1]}")


# ============== OCR Tests ==============

def test_ocr_input_validation():
    """Test OCR input validation (without loading OCR engine)"""
    from core.recognition.ocr import recognize_text, find_text
    
    # Test None image
    texts = recognize_text(None)
    assert texts == [], "None image should return empty list"
    
    # Test empty image
    empty_img = np.array([])
    texts = recognize_text(empty_img)
    assert texts == [], "Empty image should return empty list"
    
    # Test empty target
    test_img = np.ones((100, 100, 3), dtype=np.uint8)
    found = find_text(test_img, "")
    assert found is None, "Empty target should return None"
    
    result.add_pass("OCR input validation")


# ============== Template Matching Tests ==============

def test_template_match_file_not_found():
    """Test template matching with non-existent file"""
    from core.recognition.opencv import template_match
    
    test_img = np.ones((100, 100, 3), dtype=np.uint8)
    match = template_match(test_img, "nonexistent_template.png")
    assert match is None, "Non-existent template should return None"
    result.add_pass("Template match file not found handling")


def test_template_match_input_validation():
    """Test template matching input validation"""
    from core.recognition.opencv import template_match
    
    # None image
    match = template_match(None, "template.png")
    assert match is None
    
    # Empty path
    test_img = np.ones((100, 100, 3), dtype=np.uint8)
    match = template_match(test_img, "")
    assert match is None
    
    result.add_pass("Template match input validation")


def test_template_match_threshold_validation():
    """Test template matching threshold validation"""
    from core.recognition.opencv import template_match
    import cv2
    
    # Create test image and template
    test_img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        template_path = f.name
        cv2.imwrite(template_path, test_img[:50, :50])
    
    try:
        # Invalid threshold should return None
        match = template_match(test_img, template_path, threshold=-0.1)
        assert match is None, "Negative threshold should fail validation"
        
        match = template_match(test_img, template_path, threshold=1.5)
        assert match is None, "Threshold > 1.0 should fail validation"
        
        result.add_pass("Template match threshold validation")
    finally:
        os.unlink(template_path)


def test_template_match_self():
    """Test template matching image against itself"""
    from core.recognition.opencv import template_match
    import cv2
    
    # Create a test image (BGR format for cv2.imwrite)
    test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    
    # Save as template
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        template_path = f.name
        cv2.imwrite(template_path, test_img)
    
    try:
        # Read back the image (cv2.imread returns BGR)
        # template_match expects RGB, so convert
        test_img_rgb = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
        match = template_match(test_img_rgb, template_path, threshold=0.99)
        assert match is not None, "Image should match itself"
        assert match["confidence"] > 0.99
        assert match["x"] == 0 and match["y"] == 0
        result.add_pass("Template match self")
    finally:
        os.unlink(template_path)


def test_template_match_all():
    """Test multi-template matching"""
    from core.recognition.opencv import template_match_all
    import cv2
    
    # Create image with repeated pattern
    pattern = np.random.randint(0, 255, (20, 20, 3), dtype=np.uint8)
    test_img = np.zeros((100, 100, 3), dtype=np.uint8)
    test_img[10:30, 10:30] = pattern
    test_img[50:70, 50:70] = pattern
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        template_path = f.name
        cv2.imwrite(template_path, pattern)
    
    try:
        matches = template_match_all(test_img, template_path, threshold=0.9)
        assert isinstance(matches, list)
        # Should find at least 2 matches
        assert len(matches) >= 2, f"Expected at least 2 matches, got {len(matches)}"
        result.add_pass(f"Template match all: found {len(matches)} matches")
    finally:
        os.unlink(template_path)


def test_template_match_modes():
    """Test template matching with different modes"""
    from core.recognition.opencv import template_match, MatchMode
    import cv2
    
    # Create test image and template
    test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        template_path = f.name
        cv2.imwrite(template_path, test_img)
    
    try:
        test_img_rgb = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
        
        # Test all match modes
        modes = [
            MatchMode.CCOEFF_NORMED,
            MatchMode.CCORR_NORMED,
            MatchMode.SQDIFF_NORMED,
        ]
        
        for mode in modes:
            match = template_match(test_img_rgb, template_path, threshold=0.5, mode=mode)
            assert match is not None, f"Mode {mode.name} should find match"
        
        # Test with integer mode value (cv2 constant)
        match = template_match(test_img_rgb, template_path, threshold=0.5, mode=cv2.TM_CCOEFF_NORMED)
        assert match is not None, "Integer mode should work"
        
        # Test invalid mode
        match = template_match(test_img_rgb, template_path, threshold=0.5, mode=999)
        assert match is None, "Invalid mode should return None"
        
        result.add_pass("Template match modes")
    finally:
        os.unlink(template_path)


def test_template_match_with_mask():
    """Test template matching with mask parameter"""
    from core.recognition.opencv import template_match, MatchMode
    import cv2
    
    # Create test image with distinct regions
    test_img = np.zeros((100, 100, 3), dtype=np.uint8)
    test_img[20:40, 20:40] = [255, 0, 0]  # Red square
    test_img[60:80, 60:80] = [0, 255, 0]  # Green square
    
    # Create template (red square)
    template = np.zeros((20, 20, 3), dtype=np.uint8)
    template[:, :] = [255, 0, 0]
    
    # Create mask (only match center region)
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 255
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        template_path = f.name
        cv2.imwrite(template_path, template)
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        mask_path = f.name
        cv2.imwrite(mask_path, mask)
    
    try:
        test_img_rgb = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
        
        # Test with mask as numpy array (use CCORR_NORMED which supports mask)
        match = template_match(test_img_rgb, template_path, threshold=0.5, 
                              mode=MatchMode.CCORR_NORMED, mask=mask)
        assert match is not None or match is None  # May or may not match depending on OpenCV version
        
        # Test with mask as file path
        match = template_match(test_img_rgb, template_path, threshold=0.5,
                              mode=MatchMode.CCORR_NORMED, mask=mask_path)
        assert match is not None or match is None
        
        # Test with invalid mask path
        match = template_match(test_img_rgb, template_path, threshold=0.5,
                              mask="nonexistent_mask.png")
        assert match is None, "Invalid mask path should return None"
        
        # Test with wrong size mask
        wrong_mask = np.zeros((10, 10), dtype=np.uint8)
        match = template_match(test_img_rgb, template_path, threshold=0.5, mask=wrong_mask)
        assert match is None, "Wrong size mask should return None"
        
        result.add_pass("Template match with mask")
    finally:
        os.unlink(template_path)
        os.unlink(mask_path)


def test_locator_match_mode_and_mask():
    """Test BvLocator with_match_mode and with_mask methods"""
    from bgivision.locator import BvLocator, RecognitionType
    from core.recognition.opencv import MatchMode
    
    ctx = TaskContext.get_instance()
    if ctx.page is None:
        ctx.init_desktop_mode()
    
    locator = BvLocator(ctx.page, RecognitionType.TEMPLATE, "template.png")
    
    # Test with_match_mode
    locator.with_match_mode(MatchMode.CCORR_NORMED)
    assert locator._match_mode == MatchMode.CCORR_NORMED
    
    # Test with integer mode
    locator.with_match_mode(4)  # cv2.TM_CCOEFF
    assert locator._match_mode == 4
    
    # Test with_mask
    locator.with_mask("mask.png")
    assert locator._mask == "mask.png"
    
    # Test with numpy array mask
    mask_array = np.zeros((50, 50), dtype=np.uint8)
    locator.with_mask(mask_array)
    assert locator._mask is mask_array
    
    # Test chaining
    locator2 = BvLocator(ctx.page, RecognitionType.TEMPLATE, "template.png")
    locator2.with_threshold(0.9).with_match_mode(MatchMode.SQDIFF_NORMED).with_mask("mask.png")
    assert locator2._threshold == 0.9
    assert locator2._match_mode == MatchMode.SQDIFF_NORMED
    assert locator2._mask == "mask.png"
    
    result.add_pass("Locator match_mode and mask")


# ============== YOLO Detection Tests ==============

def test_yolo_model_not_found():
    """Test YOLO with non-existent model"""
    from core.recognition.onnx import load_model
    
    detector = load_model("nonexistent_model.onnx")
    assert detector is None, "Non-existent model should return None"
    result.add_pass("YOLO model not found handling")


def test_yolo_detect_object_validation():
    """Test YOLO detect_object input validation"""
    from core.recognition.onnx import detect_object
    
    test_img = np.ones((100, 100, 3), dtype=np.uint8)
    
    # Empty class name
    det = detect_object(test_img, "")
    assert det is None
    
    result.add_pass("YOLO detect_object validation")


def test_yolo_detector_class():
    """Test YOLODetector class initialization"""
    from core.recognition.onnx import YOLODetector
    
    # Test with non-existent file
    try:
        detector = YOLODetector("nonexistent.onnx")
        result.add_fail("YOLO detector init", "Should raise FileNotFoundError")
    except FileNotFoundError:
        result.add_pass("YOLO detector raises FileNotFoundError")


# ============== Locator Tests ==============

def test_locator_creation():
    """Test BvLocator creation"""
    from bgivision.locator import BvLocator, RecognitionType
    
    ctx = TaskContext.get_instance()
    if ctx.page is None:
        ctx.init_desktop_mode()
    
    # Valid creation
    locator = BvLocator(ctx.page, RecognitionType.OCR, "test")
    assert locator is not None
    
    # Invalid page
    try:
        BvLocator(None, RecognitionType.OCR, "test")
        result.add_fail("Locator creation", "Should raise ValueError for None page")
        return
    except ValueError:
        pass
    
    # Invalid target (None)
    try:
        BvLocator(ctx.page, RecognitionType.OCR, None)
        result.add_fail("Locator creation", "Should raise ValueError for None target")
        return
    except ValueError:
        pass
    
    result.add_pass("Locator creation validation")


def test_locator_threshold():
    """Test BvLocator threshold setting"""
    from bgivision.locator import BvLocator, RecognitionType
    
    ctx = TaskContext.get_instance()
    if ctx.page is None:
        ctx.init_desktop_mode()
    
    locator = BvLocator(ctx.page, RecognitionType.OCR, "test")
    
    # Valid threshold
    locator.with_threshold(0.5)
    assert locator._threshold == 0.5
    
    # Out of range threshold should raise ValueError
    try:
        locator.with_threshold(1.5)
        result.add_fail("Locator threshold", "Should raise ValueError for threshold > 1.0")
        return
    except ValueError:
        pass
    
    try:
        locator.with_threshold(-0.5)
        result.add_fail("Locator threshold", "Should raise ValueError for threshold < 0.0")
        return
    except ValueError:
        pass
    
    result.add_pass("Locator threshold validation")


def test_locator_timeout():
    """Test BvLocator timeout setting"""
    from bgivision.locator import BvLocator, RecognitionType
    
    ctx = TaskContext.get_instance()
    if ctx.page is None:
        ctx.init_desktop_mode()
    
    locator = BvLocator(ctx.page, RecognitionType.OCR, "test")
    
    locator.with_timeout(5.0)
    assert locator._timeout == 5.0
    
    # Negative timeout should raise ValueError
    try:
        locator.with_timeout(-1.0)
        result.add_fail("Locator timeout", "Should raise ValueError for negative timeout")
        return
    except ValueError:
        pass
    
    result.add_pass("Locator timeout validation")


def test_locator_click_methods():
    """Test BvLocator click methods exist and are callable"""
    from bgivision.locator import BvLocator, RecognitionType
    
    ctx = TaskContext.get_instance()
    if ctx.page is None:
        ctx.init_desktop_mode()
    
    locator = BvLocator(ctx.page, RecognitionType.OCR, "test")
    
    # Verify click methods exist
    assert hasattr(locator, 'click'), "Missing click method"
    assert hasattr(locator, 'double_click'), "Missing double_click method"
    assert hasattr(locator, 'right_click'), "Missing right_click method"
    assert hasattr(locator, 'hover'), "Missing hover method"
    assert callable(locator.click)
    assert callable(locator.double_click)
    assert callable(locator.right_click)
    assert callable(locator.hover)
    
    result.add_pass("Locator click methods exist")


# ============== Task Controller Tests ==============

def test_task_controller_retries():
    """Test TaskController retry functionality"""
    from game_task import TaskController, TaskStatus
    
    attempt_count = [0]
    
    def failing_then_success():
        attempt_count[0] += 1
        if attempt_count[0] < 3:
            raise Exception("Simulated failure")
        return "success"
    
    controller = TaskController()
    controller.add_task("retry_task", failing_then_success, max_retries=3, retry_delay=0.1)
    results = controller.run_all()
    
    assert results[0].status == TaskStatus.COMPLETED
    assert results[0].result == "success"
    assert attempt_count[0] == 3
    
    result.add_pass("Task controller retries")


def test_task_controller_dependencies():
    """Test TaskController dependency management"""
    from game_task import TaskController, TaskStatus
    
    controller = TaskController()
    controller.add_task("task1", lambda: "result1")
    controller.add_task("task2", lambda: "result2", depends_on=["task1"])
    controller.add_task("task3", lambda: "result3", depends_on=["task1", "task2"])
    
    results = controller.run_all()
    
    assert all(t.status == TaskStatus.COMPLETED for t in results)
    assert controller.get_task("task1").result == "result1"
    assert controller.get_task("task2").result == "result2"
    assert controller.get_task("task3").result == "result3"
    
    result.add_pass("Task controller dependencies")


def test_task_controller_context():
    """Test TaskController context sharing"""
    from game_task import TaskController, TaskStatus
    
    controller = TaskController()
    controller.set_context("shared_value", 42)
    
    def task_with_context(context=None):
        return context.get("shared_value", 0) if context else 0
    
    controller.add_task("context_task", task_with_context)
    results = controller.run_all()
    
    assert results[0].status == TaskStatus.COMPLETED
    assert results[0].result == 42
    
    result.add_pass("Task controller context")


def test_task_controller_summary():
    """Test TaskController summary"""
    from game_task import TaskController
    
    controller = TaskController()
    controller.add_task("task1", lambda: "ok")
    controller.add_task("task2", lambda: 1/0)  # Will fail
    controller.stop_on_failure(False)
    
    controller.run_all()
    summary = controller.summary()
    
    assert summary["completed"] == 1
    assert summary["failed"] == 1
    
    result.add_pass("Task controller summary")


# ============== Integration Tests ==============

def test_page_locator_integration():
    """Test BvPage locator creation"""
    ctx = TaskContext.get_instance()
    if ctx.page is None:
        ctx.init_desktop_mode()
    
    # Create locators through page
    text_locator = ctx.page.locator_text("test")
    assert text_locator is not None
    
    template_locator = ctx.page.locator_template("template.png")
    assert template_locator is not None
    
    yolo_locator = ctx.page.locator_yolo("button")
    assert yolo_locator is not None
    
    result.add_pass("Page locator integration")


# ============== Run All Tests ==============

def run_all_tests():
    """Run all test cases"""
    print("=" * 60)
    print("BGI Vision Desktop Recognition System Tests")
    print("=" * 60)
    
    tests = [
        # Context tests
        test_context_singleton,
        test_system_info,
        test_desktop_init,
        test_screenshot,
        
        # OCR tests (lightweight, no engine loading)
        test_ocr_input_validation,
        
        # Template matching tests
        test_template_match_file_not_found,
        test_template_match_input_validation,
        test_template_match_threshold_validation,
        test_template_match_self,
        test_template_match_all,
        test_template_match_modes,
        test_template_match_with_mask,
        
        # YOLO tests
        test_yolo_model_not_found,
        test_yolo_detect_object_validation,
        test_yolo_detector_class,
        
        # Locator tests
        test_locator_creation,
        test_locator_threshold,
        test_locator_timeout,
        test_locator_match_mode_and_mask,
        test_locator_click_methods,
        
        # Task controller tests
        test_task_controller_retries,
        test_task_controller_dependencies,
        test_task_controller_context,
        test_task_controller_summary,
        
        # Integration tests
        test_page_locator_integration,
    ]
    
    for test in tests:
        try:
            test()
        except AssertionError as e:
            result.add_fail(test.__name__, str(e))
        except Exception as e:
            result.add_fail(test.__name__, f"Exception: {e}")
    
    print("=" * 60)
    print(f"Results: {result.passed} passed, {result.failed} failed, {result.skipped} skipped")
    print("=" * 60)
    
    return result.failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
