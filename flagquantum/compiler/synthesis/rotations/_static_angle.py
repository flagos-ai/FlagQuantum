"""Read real scalar angles for compile-time synthesis decisions."""


def static_real_angle(value: object) -> float | None:
    """Return a scalar angle if selecting a rewrite can preserve gradients."""
    if type(value) is float:
        return value
    if type(value) is int:
        return float(value)
    if bool(getattr(value, "requires_grad", False)):
        return None
    item = getattr(value, "item", None)
    if callable(item):
        try:
            value = item()
        except (RuntimeError, ValueError):
            return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)
