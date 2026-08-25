"""Task context management"""

import platform
from typing import Optional


class TaskContext:
    """Singleton task context for desktop recognition"""
    
    _instance: Optional["TaskContext"] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._mode = None
        self._page = None
    
    @classmethod
    def get_instance(cls) -> "TaskContext":
        return cls()
    
    def init_desktop_mode(self):
        """Initialize for desktop mode"""
        from bgivision import BvPage
        self._mode = "desktop"
        self._page = BvPage()
        return self
    
    @property
    def page(self):
        return self._page
    
    @property
    def mode(self):
        return self._mode
    
    @staticmethod
    def get_system_info() -> dict:
        """Get system information"""
        return {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_version": platform.python_version()
        }
