"""Task controller for managing recognition tasks"""

import logging
import time
from typing import Callable, Optional, List, Dict, Any
from enum import Enum
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


class Task:
    """Represents a recognition task"""
    
    def __init__(self, name: str, action: Callable, max_retries: int = 0, 
                 retry_delay: float = 1.0, depends_on: List[str] = None):
        self.name = name
        self.action = action
        self.status = TaskStatus.PENDING
        self.result = None
        self.error = None
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.retry_count = 0
        self.depends_on = depends_on or []
        self.start_time = None
        self.end_time = None
    
    @property
    def duration(self) -> Optional[float]:
        """Get task execution duration in seconds"""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return None
    
    def run(self, context: Dict[str, Any] = None) -> "Task":
        """Execute the task with optional retry logic"""
        self.start_time = time.time()
        self.status = TaskStatus.RUNNING
        
        while True:
            try:
                # Pass context to action if it accepts kwargs
                if context:
                    import inspect
                    sig = inspect.signature(self.action)
                    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                        self.result = self.action(**context)
                    elif 'context' in sig.parameters:
                        self.result = self.action(context=context)
                    else:
                        self.result = self.action()
                else:
                    self.result = self.action()
                
                self.status = TaskStatus.COMPLETED
                self.end_time = time.time()
                logger.info(f"Task '{self.name}' completed in {self.duration:.2f}s")
                return self
            
            except Exception as e:
                self.error = str(e)
                
                if self.retry_count < self.max_retries:
                    self.retry_count += 1
                    self.status = TaskStatus.RETRYING
                    logger.warning(f"Task '{self.name}' failed, retrying ({self.retry_count}/{self.max_retries}): {e}")
                    time.sleep(self.retry_delay)
                else:
                    self.status = TaskStatus.FAILED
                    self.end_time = time.time()
                    logger.error(f"Task '{self.name}' failed after {self.retry_count} retries: {e}")
                    return self


class TaskController:
    """Controller for managing multiple tasks with dependencies and parallel execution"""
    
    def __init__(self, max_workers: int = 4):
        self._tasks: Dict[str, Task] = {}
        self._task_order: List[str] = []
        self._current_index = 0
        self._max_workers = max_workers
        self._context: Dict[str, Any] = {}
        self._stop_on_failure = True
    
    def add_task(self, name: str, action: Callable, max_retries: int = 0,
                 retry_delay: float = 1.0, depends_on: List[str] = None) -> "TaskController":
        """
        Add a task to the controller.
        
        Args:
            name: Unique task name
            action: Callable to execute
            max_retries: Number of retry attempts on failure
            retry_delay: Delay between retries in seconds
            depends_on: List of task names this task depends on
        
        Returns:
            Self for chaining
        """
        if name in self._tasks:
            raise ValueError(f"Task '{name}' already exists")
        
        task = Task(name, action, max_retries, retry_delay, depends_on)
        self._tasks[name] = task
        self._task_order.append(name)
        return self
    
    def set_context(self, key: str, value: Any) -> "TaskController":
        """Set a context value accessible to all tasks"""
        self._context[key] = value
        return self
    
    def stop_on_failure(self, stop: bool = True) -> "TaskController":
        """Configure whether to stop execution on task failure"""
        self._stop_on_failure = stop
        return self
    
    def _can_run(self, task: Task) -> bool:
        """Check if task dependencies are satisfied"""
        for dep_name in task.depends_on:
            if dep_name not in self._tasks:
                logger.error(f"Task '{task.name}' depends on unknown task '{dep_name}'")
                return False
            dep_task = self._tasks[dep_name]
            if dep_task.status != TaskStatus.COMPLETED:
                return False
        return True
    
    def _get_dependency_result(self, task: Task) -> Dict[str, Any]:
        """Get results from dependency tasks"""
        context = dict(self._context)
        for dep_name in task.depends_on:
            if dep_name in self._tasks:
                context[dep_name] = self._tasks[dep_name].result
        return context
    
    def run_all(self) -> List[Task]:
        """Run all tasks sequentially respecting dependencies"""
        for name in self._task_order:
            task = self._tasks[name]
            
            if not self._can_run(task):
                task.status = TaskStatus.CANCELLED
                task.error = "Dependencies not satisfied"
                logger.warning(f"Task '{name}' cancelled: dependencies not satisfied")
                if self._stop_on_failure:
                    break
                continue
            
            context = self._get_dependency_result(task)
            task.run(context)
            
            if task.status == TaskStatus.FAILED and self._stop_on_failure:
                logger.error(f"Stopping execution due to task '{name}' failure")
                break
        
        return list(self._tasks.values())
    
    def run_parallel(self, task_names: List[str] = None) -> List[Task]:
        """
        Run tasks in parallel (only tasks without dependencies on each other).
        
        Args:
            task_names: Specific tasks to run, or None for all independent tasks
        
        Returns:
            List of executed tasks
        """
        if task_names is None:
            # Find tasks with no dependencies
            task_names = [name for name, task in self._tasks.items() 
                         if not task.depends_on and task.status == TaskStatus.PENDING]
        
        results = []
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {}
            for name in task_names:
                if name in self._tasks:
                    task = self._tasks[name]
                    context = self._get_dependency_result(task)
                    futures[executor.submit(task.run, context)] = task
            
            for future in as_completed(futures):
                task = futures[future]
                results.append(task)
        
        return results
    
    def run_next(self) -> Optional[Task]:
        """Run next pending task"""
        while self._current_index < len(self._task_order):
            name = self._task_order[self._current_index]
            task = self._tasks[name]
            self._current_index += 1
            
            if task.status != TaskStatus.PENDING:
                continue
            
            if not self._can_run(task):
                task.status = TaskStatus.CANCELLED
                task.error = "Dependencies not satisfied"
                continue
            
            context = self._get_dependency_result(task)
            task.run(context)
            return task
        
        return None
    
    def get_task(self, name: str) -> Optional[Task]:
        """Get task by name"""
        return self._tasks.get(name)
    
    def get_results(self) -> Dict[str, Any]:
        """Get all completed task results"""
        return {name: task.result for name, task in self._tasks.items() 
                if task.status == TaskStatus.COMPLETED}
    
    def reset(self):
        """Reset all tasks to pending state"""
        self._current_index = 0
        for task in self._tasks.values():
            task.status = TaskStatus.PENDING
            task.result = None
            task.error = None
            task.retry_count = 0
            task.start_time = None
            task.end_time = None
    
    def summary(self) -> Dict[str, int]:
        """Get execution summary"""
        summary = {status.value: 0 for status in TaskStatus}
        for task in self._tasks.values():
            summary[task.status.value] += 1
        return summary
