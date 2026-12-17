"""Optional CPU matching on a Stim DEM retaining correlated error groups.

A DecodingGraph drops the separators between components of one fault. Require
the original decomposed DEM here and keep the graph registry unchanged.
"""

from importlib import import_module

import numpy as np
from numpy.typing import NDArray

from flagquantum.errors import CapabilityError
from flagquantum.qec.adapters.pymatching import _pymatching


class CorrelatedMatcher:
    """Compile once per worker. Inputs and outputs are unpacked CPU bits."""

    def __init__(self, dem_text: str, *, correlated: bool = True) -> None:
        if not isinstance(dem_text, str) or not dem_text.strip():
            raise ValueError("expected decomposed Stim DEM text")
        if not isinstance(correlated, bool):
            raise TypeError("correlated must be bool")
        sdk = _pymatching()
        try:
            stim = import_module("stim")
        except ImportError as exc:
            raise CapabilityError("Stim is required to read DEM text") from exc
        dem = stim.DetectorErrorModel(dem_text)
        for instruction in dem.flattened():
            if instruction.type != "error":
                continue
            degree = 0
            for target in instruction.targets_copy():
                if target.is_separator():
                    degree = 0
                elif target.is_relative_detector_id():
                    degree += 1
                    if degree > 2:
                        raise CapabilityError("decompose hyperedges before matching")
        self._correlated = correlated
        self.num_detectors = dem.num_detectors
        self.num_observables = dem.num_observables
        try:
            self._graph = sdk.Matching.from_detector_error_model(
                dem, enable_correlations=correlated
            )
        except (TypeError, ValueError, RuntimeError) as exc:
            raise CapabilityError(f"cannot compile matching DEM: {exc}") from exc

    def decode_batch(self, shots: NDArray[np.bool_]) -> NDArray[np.bool_]:
        """Return one logical bit vector per detector row, in input order."""
        if (
            not isinstance(shots, np.ndarray)
            or shots.dtype != np.bool_
            or shots.ndim != 2
            or shots.shape[1] != self.num_detectors
        ):
            raise ValueError("expected a boolean matrix with one column per detector")
        shape = (len(shots), self.num_observables)
        if not len(shots):
            return np.empty(shape, dtype=bool)
        try:
            y: NDArray[np.uint8] = self._graph.decode_batch(
                shots, enable_correlations=self._correlated
            )
        except (TypeError, ValueError, RuntimeError) as exc:
            raise CapabilityError(f"matching failed: {exc}") from exc
        if y.shape != shape or y.dtype != np.uint8 or np.any(y > 1):
            raise CapabilityError("invalid logical predictions")
        return y.astype(bool)
