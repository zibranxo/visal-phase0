# utils/logging_utils.py
import logging
from pathlib import Path
from datetime import datetime
import sys


def setup_logger(
    name: str,
    log_dir: str,
    filename: str = None,
) -> logging.Logger:
    """
    Setup logger.
    
    Args:
        name: Logger name
        log_dir: Directory to save logs
        filename: Log filename (if None, uses timestamp)
        
    Returns:
        Logger
    """
    # Create log directory
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []  # Clear existing handlers
    
    # Create formatters
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if filename is None:
        filename = f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    file_handler = logging.FileHandler(log_dir / filename)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


class MetricTracker:
    """Track metrics during training."""
    
    def __init__(self):
        """Initialize tracker."""
        self.metrics = {}
        self.history = {}
    
    def update(self, metrics: dict):
        """Update current metrics."""
        for key, value in metrics.items():
            if key not in self.history:
                self.history[key] = []
            
            if isinstance(value, float):
                self.history[key].append(value)
                self.metrics[key] = value
    
    def get_average(self, key: str, last_n: int = None) -> float:
        """Get average of metric."""
        if key not in self.history:
            return 0.0
        
        values = self.history[key]
        if last_n is not None:
            values = values[-last_n:]
        
        return sum(values) / len(values) if values else 0.0
    
    def reset(self):
        """Reset current metrics (keep history)."""
        self.metrics = {}
    
    def get_latest(self, key: str) -> float:
        """Get latest value of metric."""
        return self.metrics.get(key, 0.0)