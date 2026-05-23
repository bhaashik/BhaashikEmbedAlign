"""Logging utilities."""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


def setup_logger(name: str = 'bilingual_embeddings',
                 level: str = 'INFO',
                 log_file: Optional[str] = None,
                 log_to_console: bool = True) -> logging.Logger:
    """
    Setup logger with file and console handlers.

    Args:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file
        log_to_console: Whether to log to console

    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)

    # Clear existing handlers
    logger.handlers = []

    # Set level
    level_map = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL
    }
    logger.setLevel(level_map.get(level.upper(), logging.INFO))

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


class ProgressLogger:
    """Simple progress logger."""

    def __init__(self, total: int, name: str = 'Progress'):
        """
        Initialize progress logger.

        Args:
            total: Total number of items
            name: Progress bar name
        """
        self.total = total
        self.name = name
        self.current = 0
        self.start_time = datetime.now()

    def update(self, n: int = 1) -> None:
        """
        Update progress.

        Args:
            n: Number of items processed
        """
        self.current += n

        if self.current % max(1, self.total // 20) == 0 or self.current == self.total:
            self._print_progress()

    def _print_progress(self) -> None:
        """Print progress bar."""
        percentage = (self.current / self.total) * 100
        elapsed = (datetime.now() - self.start_time).total_seconds()
        rate = self.current / elapsed if elapsed > 0 else 0

        bar_length = 40
        filled = int(bar_length * self.current / self.total)
        bar = '=' * filled + '-' * (bar_length - filled)

        print(f'\r{self.name}: [{bar}] {percentage:.1f}% '
              f'({self.current}/{self.total}) '
              f'[{elapsed:.1f}s, {rate:.1f}it/s]',
              end='', flush=True)

        if self.current == self.total:
            print()  # New line at end

    def close(self) -> None:
        """Close progress logger."""
        if self.current < self.total:
            self.current = self.total
            self._print_progress()


def log_experiment_info(logger: logging.Logger,
                        config: dict,
                        output_dir: str) -> None:
    """
    Log experiment configuration.

    Args:
        logger: Logger instance
        config: Configuration dictionary
        output_dir: Output directory
    """
    logger.info("=" * 80)
    logger.info("Starting Bilingual Embeddings Experiment")
    logger.info("=" * 80)

    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Configuration:")

    for section, settings in config.items():
        logger.info(f"  {section}:")
        if isinstance(settings, dict):
            for key, value in settings.items():
                logger.info(f"    {key}: {value}")
        else:
            logger.info(f"    {settings}")

    logger.info("=" * 80)
