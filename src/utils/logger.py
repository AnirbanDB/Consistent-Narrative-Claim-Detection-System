"""Logging utility using loguru.

Provides structured logging with file and console output.
"""

import sys
from pathlib import Path
from loguru import logger


def setup_logger(
    log_file: str = "Data/outputs/experiment.log",
    log_level: str = "INFO",
    rotation: str = "10 MB"
) -> None:
    """Setup logger with file and console output.
    
    Args:
        log_file: Path to log file
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        rotation: Log file rotation size
    """
    # Remove default handler
    logger.remove()
    
    # Add console handler with colors
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level,
        colorize=True
    )
    
    # Add file handler
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=log_level,
        rotation=rotation,
        compression="zip"
    )
    
    logger.info(f"Logger initialized. Log file: {log_file}")


def get_logger():
    """Get the configured logger instance.
    
    Returns:
        Logger instance
    """
    return logger
