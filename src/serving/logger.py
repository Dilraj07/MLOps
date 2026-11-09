"""
Production Structured JSON Logger for Energy RL Controller Serving.
Formats logs as valid single-line JSON with timestamps, correlation IDs,
and structured event metadata for ingestion into Elasticsearch / Loki / CloudWatch,
with dual emission to stdout and persistent rotating disk logs.
"""
import json
import logging
import os
import time
from logging.handlers import RotatingFileHandler
from typing import Any, Dict, Optional

LOG_DIR = os.getenv("LOG_DIR", "logs")
LOG_FILE = os.getenv("LOG_FILE", os.path.join(LOG_DIR, "serving.log"))


class StructuredJsonFormatter(logging.Formatter):
    """Format log records as structured single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        log_obj: Dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "correlation_id") and record.correlation_id:
            log_obj["correlation_id"] = record.correlation_id
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            log_obj.update(record.extra_data)
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_obj)


def setup_structured_logger(
    name: str = "serving_api",
    level: int = logging.INFO,
    log_file_path: Optional[str] = None,
) -> logging.Logger:
    """Configure and return a structured JSON logger with stream and rotating file handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        formatter = StructuredJsonFormatter()

        # 1. Console Stream Handler (stdout / container log collection)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        # 2. Persistent Rotating File Handler (on-disk production storage)
        target_file = log_file_path or LOG_FILE
        try:
            os.makedirs(os.path.dirname(os.path.abspath(target_file)), exist_ok=True)
            file_handler = RotatingFileHandler(
                target_file,
                maxBytes=10 * 1024 * 1024,  # 10 MB per log segment
                backupCount=5,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception as e:
            # Fallback gracefully if disk permissions prevent file writing
            logger.warning(f"Could not initialize RotatingFileHandler at {target_file}: {e}")

        logger.propagate = False
    return logger


logger = setup_structured_logger("energy_serving")


