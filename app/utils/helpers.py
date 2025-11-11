"""Utility functions for GenAi Project."""
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO"):
    """Configure logging for the application."""
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info(f"Logging configured at level {log_level}")


def log_query_response(query: str, response: str) -> None:
    """Log a query and its response."""
    logger.debug(f"Query: {query[:100]}...")
    logger.debug(f"Response: {response[:100]}...")


def format_error(error: Exception) -> Dict[str, Any]:
    """Format an error for API response."""
    return {
        "error": str(error),
        "error_type": type(error).__name__,
    }
