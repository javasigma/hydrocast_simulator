"""Centralized logging configuration."""
import logging
import os
import sys

def setup_logging():
    """Configure root logger based on HYDROCAST_LOG environment variable."""
    level_str = os.environ.get("HYDROCAST_LOG", "INFO").upper()
    level = getattr(logging, level_str, logging.INFO)
    
    # Format: 12:34:56 [INFO] module_name: message
    fmt = "%(asctime)s [%(levelname)s] %(module)s: %(message)s"
    datefmt = "%H:%M:%S"
    
    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt=datefmt,
        stream=sys.stdout,
        force=True
    )
    
    # Suppress overly verbose matplotlib/sklearn internal logs
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)