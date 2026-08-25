"""Main entry point for BGI Vision Desktop Recognition System"""

import sys
import time
import signal
import logging
import argparse
import os
from game_task import TaskContext, TaskController, TaskStatus

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

running = True


def signal_handler(signum, frame):
    """Handle shutdown signals"""
    global running
    logger.info("Received shutdown signal")
    running = False


def run_demo_tasks(ctx):
    """Run demonstration tasks to show system capabilities"""
    from core.recognition.ocr import get_ocr_engine
    
    print("\n--- Running Demo Tasks ---\n")
    
    controller = TaskController()
    
    # Task 1: Screenshot
    def task_screenshot():
        img = ctx.page.screenshot()
        return f"Captured {img.size[0]}x{img.size[1]}"
    
    # Task 2: Check OCR engine
    def task_check_ocr():
        engine = get_ocr_engine()
        if engine:
            return "PaddleOCR ready"
        return "PaddleOCR not available (install paddleocr)"
    
    # Task 3: Check template directory
    def task_check_templates():
        template_dir = "templates"
        if os.path.exists(template_dir):
            files = [f for f in os.listdir(template_dir) if f.endswith('.png')]
            return f"Found {len(files)} template(s)"
        return "No templates directory"
    
    # Task 4: Check models directory
    def task_check_models():
        model_dir = "models"
        if os.path.exists(model_dir):
            files = [f for f in os.listdir(model_dir) if f.endswith('.onnx')]
            if files:
                return f"Found {len(files)} model(s): {', '.join(files)}"
            return "No ONNX models found (see models/README.md)"
        return "No models directory"
    
    # Task 5: Create locators
    def task_create_locators():
        text_loc = ctx.page.locator_ocr("test")
        template_loc = ctx.page.locator_template("templates/sample_button.png")
        return "Locators created successfully"
    
    controller.add_task("Screenshot capture", task_screenshot)
    controller.add_task("OCR engine check", task_check_ocr)
    controller.add_task("Template check", task_check_templates)
    controller.add_task("Model check", task_check_models)
    controller.add_task("Locator creation", task_create_locators)
    
    results = controller.run_all()
    
    for task in results:
        if task.status == TaskStatus.COMPLETED:
            print(f"  ✓ {task.name}: {task.result}")
        else:
            print(f"  ✗ {task.name}: {task.error}")
    
    print()


def main():
    """Main function"""
    global running
    
    parser = argparse.ArgumentParser(description="BGI Vision Desktop Recognition System")
    parser.add_argument("--demo", action="store_true", help="Run demo tasks and exit")
    parser.add_argument("--service", action="store_true", help="Run as background service")
    args = parser.parse_args()
    
    # Setup signal handlers
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    
    print("BGI Vision - Desktop Recognition System")
    print("=" * 40)
    
    try:
        # Initialize context
        ctx = TaskContext.get_instance()
        
        # Print system info
        info = ctx.get_system_info()
        print(f"System: {info['system']} {info['release']}")
        print(f"Python: {info['python_version']}")
        print(f"Machine: {info['machine']}")
        
        # Initialize desktop mode
        ctx.init_desktop_mode()
        print(f"\nMode: {ctx.mode}")
        
        # Capture screenshot (may be MOCK in headless)
        img = ctx.page.screenshot()
        print(f"Screen size: {img.size[0]}x{img.size[1]}")
        
        # Check if running in headless mode
        try:
            import pyautogui
            pyautogui.screenshot()
            print("Display: Available")
        except Exception:
            print("Display: Not available (MOCK mode - screenshots return black image)")
        
        print("\n✓ System initialized successfully")
        
        # Run demo tasks
        if args.demo or not args.service:
            run_demo_tasks(ctx)
        
        if args.demo:
            print("Demo completed.")
            return 0
        
        if args.service:
            logger.info("BGI Vision service started")
            print("Service running... Press Ctrl+C to stop")
            
            while running:
                time.sleep(1)
            
            logger.info("BGI Vision service stopped")
            print("Service stopped")
        else:
            print("Run with --service to start as background service")
            print("Run with --demo to run demo tasks only")
            print("Run 'python demo.py' for full demonstration")
        
        return 0
    
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        print(f"\n✗ Startup failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
