#!/usr/bin/env python3
"""
Demo script for BGI Vision Desktop Recognition System

This script demonstrates the core functionality without requiring
a display or actual YOLO model files.

Usage:
    python demo.py [--with-display]
"""

import sys
import os
import logging
import argparse
import numpy as np
from PIL import Image, ImageDraw

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_test_image() -> np.ndarray:
    """Create a test image with text and shapes for demo"""
    img = Image.new('RGB', (800, 600), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    
    # Draw some UI elements
    # Title bar
    draw.rectangle([0, 0, 800, 50], fill=(50, 50, 50))
    draw.text((20, 15), "BGI Vision Demo Window", fill=(255, 255, 255))
    
    # Buttons
    draw.rectangle([50, 100, 150, 140], fill=(70, 130, 180), outline=(255, 255, 255))
    draw.text((75, 112), "Click", fill=(255, 255, 255))
    
    draw.rectangle([200, 100, 300, 140], fill=(60, 179, 113), outline=(255, 255, 255))
    draw.text((225, 112), "Start", fill=(255, 255, 255))
    
    # Text content
    draw.text((50, 200), "Hello World", fill=(0, 0, 0))
    draw.text((50, 230), "这是中文测试文本", fill=(0, 0, 0))
    draw.text((50, 260), "Recognition Test 123", fill=(0, 0, 0))
    
    # Icons/shapes (simulating detectable objects)
    draw.ellipse([50, 350, 100, 400], fill=(255, 100, 100))
    draw.rectangle([150, 350, 200, 400], fill=(100, 100, 255))
    
    return np.array(img)


def demo_template_matching():
    """Demonstrate template matching functionality"""
    print("\n" + "=" * 50)
    print("Demo 1: Template Matching")
    print("=" * 50)
    
    from core.recognition.opencv import template_match, template_match_all
    
    # Get the directory where demo.py is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    template_path = os.path.join(script_dir, "templates", "sample_button.png")
    
    # Create test image
    test_img = create_test_image()
    
    if not os.path.exists(template_path):
        print(f"⚠ Template file not found: {template_path}")
        print("  Creating a simple template for demo...")
        
        # Ensure templates directory exists
        os.makedirs(os.path.dirname(template_path), exist_ok=True)
        
        # Create template from test image region
        button_img = Image.new('RGB', (100, 40), color=(70, 130, 180))
        draw = ImageDraw.Draw(button_img)
        draw.rectangle([0, 0, 99, 39], outline=(255, 255, 255))
        draw.text((25, 12), "Click", fill=(255, 255, 255))
        button_img.save(template_path)
    
    # Single match
    result = template_match(test_img, template_path, threshold=0.5)
    if result:
        print(f"✓ Found template at ({result['x']}, {result['y']})")
        print(f"  Confidence: {result['confidence']:.3f}")
        print(f"  Size: {result['width']}x{result['height']}")
    else:
        print("✗ Template not found (this is expected with generated images)")
    
    # Multi match
    results = template_match_all(test_img, template_path, threshold=0.3)
    print(f"  Total matches found: {len(results)}")


def demo_ocr_recognition():
    """Demonstrate OCR functionality"""
    print("\n" + "=" * 50)
    print("Demo 2: OCR Text Recognition")
    print("=" * 50)
    
    from core.recognition.ocr import recognize_text, find_text, get_ocr_engine
    
    # Check OCR engine
    engine = get_ocr_engine()
    if engine is None:
        print("⚠ PaddleOCR not available, skipping OCR demo")
        print("  Install with: pip install paddlepaddle paddleocr")
        return
    
    # Create test image
    test_img = create_test_image()
    
    # Recognize all text
    print("\nRecognizing all text in image...")
    texts = recognize_text(test_img)
    
    if texts:
        print(f"✓ Found {len(texts)} text regions:")
        for i, t in enumerate(texts[:5]):  # Show first 5
            print(f"  [{i+1}] \"{t['text']}\" (conf: {t['confidence']:.2f})")
    else:
        print("✗ No text detected")
    
    # Find specific text
    print("\nSearching for 'Hello'...")
    result = find_text(test_img, "Hello", fuzzy=True)
    if result:
        print(f"✓ Found: \"{result['text']}\" at ({result['x']}, {result['y']})")
    else:
        print("✗ Text not found")


def demo_yolo_detection():
    """Demonstrate YOLO detection functionality"""
    print("\n" + "=" * 50)
    print("Demo 3: YOLO Object Detection")
    print("=" * 50)
    
    from core.recognition.onnx import load_model, detect_all_objects
    
    model_path = "models/yolo.onnx"
    
    if not os.path.exists(model_path):
        print(f"⚠ Model file not found: {model_path}")
        print("  YOLO detection requires an ONNX model file.")
        print("  See models/README.md for download instructions.")
        print("\n  Showing mock detection results for demo:")
        
        # Mock results for demonstration
        mock_results = [
            {"class_name": "button", "confidence": 0.92, "x": 50, "y": 100, "width": 100, "height": 40},
            {"class_name": "button", "confidence": 0.89, "x": 200, "y": 100, "width": 100, "height": 40},
            {"class_name": "icon", "confidence": 0.85, "x": 50, "y": 350, "width": 50, "height": 50},
        ]
        for det in mock_results:
            print(f"  [MOCK] {det['class_name']}: {det['confidence']:.2f} at ({det['x']}, {det['y']})")
        return
    
    # Load model and detect
    detector = load_model(model_path)
    if detector:
        test_img = create_test_image()
        detections = detector.detect(test_img, conf_thresh=0.5)
        
        if detections:
            print(f"✓ Detected {len(detections)} objects:")
            for det in detections:
                print(f"  {det['class_name']}: {det['confidence']:.2f} at ({det['x']}, {det['y']})")
        else:
            print("✗ No objects detected")


def demo_locator_api():
    """Demonstrate high-level Locator API"""
    print("\n" + "=" * 50)
    print("Demo 4: High-Level Locator API")
    print("=" * 50)
    
    from bgivision import BvPage
    from bgivision.locator import RecognitionType
    
    # Get the directory where demo.py is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    template_path = os.path.join(script_dir, "templates", "sample_button.png")
    
    # Note: In headless mode, screenshot returns a black image
    page = BvPage()
    
    print("\nCreating locators (chainable API):")
    
    # Template locator
    template_loc = page.locator_template(template_path) \
        .with_threshold(0.8) \
        .with_timeout(5.0)
    print(f"  ✓ Template locator: threshold={template_loc._threshold}, timeout={template_loc._timeout}s")
    
    # OCR locator
    ocr_loc = page.locator_ocr("Hello") \
        .with_fuzzy(True) \
        .with_timeout(3.0)
    print(f"  ✓ OCR locator: fuzzy={ocr_loc._fuzzy}, timeout={ocr_loc._timeout}s")
    
    # YOLO locator
    yolo_loc = page.locator_yolo("button") \
        .with_threshold(0.5)
    print(f"  ✓ YOLO locator: threshold={yolo_loc._threshold}")
    
    print("\nLocator methods available:")
    print("  - find()         : Find first match")
    print("  - find_all()     : Find all matches")
    print("  - wait()         : Wait for element to appear")
    print("  - exists()       : Check if element exists")
    print("  - click()        : Click on the element")
    print("  - double_click() : Double-click on the element")
    print("  - right_click()  : Right-click on the element")
    print("  - hover()        : Move mouse to element")
    
    print("\nExample usage:")
    print("  # Find and click a button")
    print("  page.locator_ocr('Submit').click()")
    print("  # Wait for element and double-click")
    print("  page.locator_template('icon.png').double_click()")


def demo_task_context():
    """Demonstrate TaskContext functionality"""
    print("\n" + "=" * 50)
    print("Demo 5: Task Context Management")
    print("=" * 50)
    
    from game_task import TaskContext, TaskController, TaskStatus
    
    # Singleton context
    ctx = TaskContext.get_instance()
    
    # System info
    info = ctx.get_system_info()
    print(f"\nSystem Information:")
    print(f"  OS: {info['system']} {info['release']}")
    print(f"  Python: {info['python_version']}")
    print(f"  Machine: {info['machine']}")
    
    # Task controller demo with advanced features
    print("\nTask Controller Demo (with retries and dependencies):")
    controller = TaskController()
    
    # Set shared context
    controller.set_context("multiplier", 10)
    
    # Add tasks with dependencies
    controller.add_task("Task 1", lambda: "Base Result")
    controller.add_task("Task 2", lambda: "Dependent Result", depends_on=["Task 1"])
    controller.add_task("Task 3", lambda: "Final Result", depends_on=["Task 1", "Task 2"])
    
    results = controller.run_all()
    for task in results:
        status_icon = "✓" if task.status == TaskStatus.COMPLETED else "✗"
        duration = f" ({task.duration:.3f}s)" if task.duration else ""
        print(f"  {status_icon} {task.name}: {task.status.value}{duration} -> {task.result}")
    
    # Show summary
    summary = controller.summary()
    print(f"\nSummary: {summary['completed']} completed, {summary['failed']} failed")
    
    print("\nAdvanced TaskController features:")
    print("  - Retry support: add_task(..., max_retries=3)")
    print("  - Dependencies: add_task(..., depends_on=['task1'])")
    print("  - Shared context: set_context('key', value)")
    print("  - Parallel execution: run_parallel()")


def main():
    parser = argparse.ArgumentParser(description="BGI Vision Demo")
    parser.add_argument("--with-display", action="store_true",
                        help="Run with actual display (requires GUI environment)")
    args = parser.parse_args()
    
    print("=" * 50)
    print("BGI Vision - Desktop Recognition System Demo")
    print("=" * 50)
    
    if args.with_display:
        print("\nRunning with display mode enabled")
        print("Note: Requires GUI environment (X11/Wayland/macOS)")
    else:
        print("\nRunning in headless mode (no display required)")
        print("Screenshots will use fallback black images")
    
    try:
        demo_template_matching()
        demo_ocr_recognition()
        demo_yolo_detection()
        demo_locator_api()
        demo_task_context()
        
        print("\n" + "=" * 50)
        print("Demo completed successfully!")
        print("=" * 50)
        return 0
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
