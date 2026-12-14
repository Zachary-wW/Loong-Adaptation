"""Agent-first task inspection and deterministic task formulation."""


SCHEMA_VERSION = "1"


class GoalError(Exception):
    """A user-actionable inspection or formulation failure."""
