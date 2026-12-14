"""Trusted task preparation, not a training framework or a Judge."""

SCHEMA_VERSION = "1"


class TaskError(Exception):
    """A blocked or invalid task that must not publish a frozen record."""
