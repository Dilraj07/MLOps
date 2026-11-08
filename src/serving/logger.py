"""
Production Structured JSON Logger for Energy RL Controller Serving.
Formats logs as valid single-line JSON with timestamps, correlation IDs,
and structured event metadata for ingestion into Elasticsearch / Loki / CloudWatch.
"""
import json
import logging
import time
from typing import Any, Dict, Optional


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


def setup_structured_logger(name: str = "serving_api", level: int = logging.INFO) -> logging.Logger:
    """Configure and return a structured JSON logger with stream handler."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredJsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger


logger = setup_structured_logger("energy_serving")

