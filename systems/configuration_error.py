"""Configuration exception raised for missing or malformed experiment configs."""

from __future__ import annotations


class ConfigurationError(ValueError):
    """Raised when an experiment configuration is missing or malformed."""
