"""Shared Triton tensor primitives."""


class LayoutBMMRankError(ValueError):
    """A valid BMM layout exceeds the implementation's addressable rank."""
