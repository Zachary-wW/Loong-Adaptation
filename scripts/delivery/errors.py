"""Delivery-specific failures."""


class DeliveryError(ValueError):
    """An input or archived-evidence invariant did not hold."""
