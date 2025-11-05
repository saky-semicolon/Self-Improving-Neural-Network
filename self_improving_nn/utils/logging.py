"""Logging utilities for the Self-Improving Neural Network framework."""

import logging
import sys
from typing import Optional
from pathlib import Path
from rich.logging import RichHandler
from rich.console import Console


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    use_rich: bool = True
) -> logging.Logger:
    """
    Setup logging configuration with optional file output and rich formatting.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file
        use_rich: Whether to use rich formatting for console output
    
    Returns:
        Configured logger
    """
    # Clear any existing handlers
    logging.getLogger().handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Setup console handler
    if use_rich:
        console_handler = RichHandler(
            console=Console(stderr=True),
            show_time=True,
            show_path=True
        )
        console_handler.setFormatter(logging.Formatter('%(message)s'))
    else:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
    
    # Setup file handler if specified
    handlers = [console_handler]
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        handlers=handlers,
        force=True
    )
    
    return logging.getLogger()


def get_logger(name: str) -> logging.Logger:
    """Get a logger with the specified name."""
    return logging.getLogger(name)


class TensorBoardLogger:
    """Simple TensorBoard logger wrapper."""
    
    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=self.log_dir)
            self._available = True
        except ImportError:
            self.writer = None
            self._available = False
            logging.warning("TensorBoard not available. Install with: pip install tensorboard")
    
    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log a scalar value."""
        if self._available:
            self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int) -> None:
        """Log multiple scalar values."""
        if self._available:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_histogram(self, tag: str, values, step: int) -> None:
        """Log a histogram of values."""
        if self._available:
            self.writer.add_histogram(tag, values, step)
    
    def log_image(self, tag: str, img_tensor, step: int) -> None:
        """Log an image tensor."""
        if self._available:
            self.writer.add_image(tag, img_tensor, step)
    
    def close(self) -> None:
        """Close the logger."""
        if self._available and self.writer:
            self.writer.close()


class WandBLogger:
    """Weights & Biases logger wrapper."""
    
    def __init__(self, project: str, name: Optional[str] = None, config: Optional[dict] = None):
        try:
            import wandb
            self.wandb = wandb
            self.run = wandb.init(project=project, name=name, config=config)
            self._available = True
        except ImportError:
            self.wandb = None
            self.run = None
            self._available = False
            logging.warning("Weights & Biases not available. Install with: pip install wandb")
    
    def log(self, data: dict, step: Optional[int] = None) -> None:
        """Log data to wandb."""
        if self._available:
            self.wandb.log(data, step=step)
    
    def finish(self) -> None:
        """Finish the wandb run."""
        if self._available and self.run:
            self.run.finish()


class MetricsLogger:
    """Unified metrics logger that can output to multiple backends."""
    
    def __init__(self, 
                 log_dir: str = "./logs",
                 use_tensorboard: bool = True,
                 use_wandb: bool = False,
                 wandb_project: Optional[str] = None,
                 wandb_name: Optional[str] = None,
                 wandb_config: Optional[dict] = None):
        
        self.loggers = []
        
        if use_tensorboard:
            tb_logger = TensorBoardLogger(log_dir)
            if tb_logger._available:
                self.loggers.append(tb_logger)
        
        if use_wandb and wandb_project:
            wb_logger = WandBLogger(wandb_project, wandb_name, wandb_config)
            if wb_logger._available:
                self.loggers.append(wb_logger)
    
    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log scalar to all available loggers."""
        for logger in self.loggers:
            if hasattr(logger, 'log_scalar'):
                logger.log_scalar(tag, value, step)
            elif hasattr(logger, 'log'):
                logger.log({tag: value}, step=step)
    
    def log_dict(self, data: dict, step: int) -> None:
        """Log dictionary of metrics."""
        for logger in self.loggers:
            if hasattr(logger, 'log'):
                logger.log(data, step=step)
            else:
                for key, value in data.items():
                    if hasattr(logger, 'log_scalar'):
                        logger.log_scalar(key, value, step)
    
    def close(self) -> None:
        """Close all loggers."""
        for logger in self.loggers:
            if hasattr(logger, 'close'):
                logger.close()
            elif hasattr(logger, 'finish'):
                logger.finish()
