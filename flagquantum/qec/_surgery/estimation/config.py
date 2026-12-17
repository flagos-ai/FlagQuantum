"""Normalize implied sampling options before validating backend combinations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.accelerators.multi_device import _validate_devices
from flagquantum.qec._surgery.execution.vm import _validate_decoder
from flagquantum.qec._surgery.planning.schedule import validate_surgery_execution
from flagquantum.qec._surgery.sampling.adaptive import _check_expected, _validate_budget


@dataclass(frozen=True, slots=True, kw_only=True)
class _Options:
    expected: str
    noise: float
    shots_by_order: tuple[int, ...]
    certify_triples: bool
    direct_four: bool
    split_eight: bool
    bound_four: bool
    refine_four: bool | Literal["pair", "direct"]
    bound_eight: bool
    direct_five: bool
    direct_six: bool
    adaptive: bool
    target_width: float | None
    checkpoint: str | Path | None
    extra_shots: int | None
    auto_extend: bool
    tilted: bool | Literal["multiscale"]
    batch_shots: int
    seed: int
    confidence: float
    matching_backend: str
    decoder_workers: int
    decoder_device: Literal["cpu", "mps", "cuda", "flagos", "auto"]
    decoder_pipeline: bool
    sampling_kernel: Literal["torch", "triton"]
    sampling_device: Literal["cpu", "cuda"]
    sampling_workers: int
    decoder_devices: tuple[int, ...] | None
    effect_backend: Literal["numpy", "flaggems"]
    window: int
    commit: int

    @property
    def direct_refine(self) -> bool:
        return self.refine_four == "direct"

    @property
    def pair_refine(self) -> bool:
        return self.refine_four in ("pair", "direct")

    def validated(self, plan: _Row) -> _Options:
        direct_five = self.direct_five
        bound_four = self.bound_four
        split_eight = self.split_eight
        direct_four = self.direct_four
        certify_triples = self.certify_triples
        validate_surgery_execution(plan)
        if type(certify_triples) is not bool:
            raise ValueError("certify_triples must be boolean")
        if type(direct_four) is not bool:
            raise ValueError("direct_four must be boolean")
        if type(split_eight) is not bool:
            raise ValueError("split_eight must be boolean")
        if type(bound_four) is not bool:
            raise ValueError("bound_four must be boolean")
        if type(direct_five) is not bool:
            raise ValueError("direct_five must be boolean")
        if type(self.direct_six) is not bool:
            raise ValueError("direct_six must be boolean")
        direct_five = direct_five or self.direct_six
        if type(self.adaptive) is not bool:
            raise ValueError("adaptive must be boolean")
        if self.target_width is not None and (
            type(self.target_width) not in (int, float)
            or not 0 < self.target_width <= 1
        ):
            raise ValueError("target_width must be in (0, 1]")
        if self.checkpoint is not None:
            if not isinstance(self.checkpoint, (str, Path)) or not self.checkpoint:
                raise ValueError("checkpoint must be a file path")
            if self.target_width is None:
                raise ValueError("checkpoint requires target_width")
        if self.extra_shots is not None:
            if type(self.extra_shots) is not int or self.extra_shots < 0:
                raise ValueError("extra_shots must be a nonnegative integer")
            if self.checkpoint is None:
                raise ValueError("extra_shots requires a checkpoint")
        if type(self.auto_extend) is not bool:
            raise ValueError("auto_extend must be boolean")
        if self.auto_extend and self.target_width is None:
            raise ValueError("auto_extend requires target_width")
        if type(self.tilted) is not bool and not (
            type(self.tilted) is str and self.tilted == "multiscale"
        ):
            raise ValueError("tilted must be boolean or 'multiscale'")
        if self.tilted and self.target_width is None:
            raise ValueError("tilted requires target_width")
        if type(self.refine_four) is not bool and not (
            type(self.refine_four) is str and self.refine_four in ("pair", "direct")
        ):
            raise ValueError("refine_four must be boolean, 'pair' or 'direct'")
        if type(self.bound_eight) is not bool:
            raise ValueError("bound_eight must be boolean")
        bound_four = (
            bound_four or direct_five or bool(self.refine_four) or self.bound_eight
        )
        split_eight = split_eight or bound_four
        direct_four = direct_four or split_eight
        certify_triples = certify_triples or direct_four

        normalized = replace(
            self,
            direct_five=direct_five,
            bound_four=bound_four,
            split_eight=split_eight,
            direct_four=direct_four,
            certify_triples=certify_triples,
        )
        normalized._validate_backend(plan)
        return normalized

    def _validate_backend(self, plan: _Row) -> None:
        _check_expected(self.expected, plan["logical_qubits"])
        if (
            not isinstance(self.shots_by_order, tuple)
            or not self.shots_by_order
            or any(type(x) is not int or x < 1 for x in self.shots_by_order)
        ):
            raise ValueError(
                "shots_by_order must be a nonempty tuple of positive budgets"
            )
        _validate_budget(
            sum(self.shots_by_order), self.batch_shots, self.seed, self.confidence
        )
        _validate_decoder(
            plan,
            "hybrid",
            self.matching_backend,
            self.batch_shots,
            self.seed,
            self.window,
            self.commit,
            self.noise,
        )
        if self.matching_backend == "fused":
            raise ValueError("stratification requires pymatching or native matching")
        if type(self.decoder_workers) is not int or not 1 <= self.decoder_workers <= 10:
            raise ValueError("decoder_workers must be between 1 and 10")
        if self.decoder_workers > 1 and self.matching_backend != "native":
            raise ValueError("multiple decoder_workers require native matching")
        if self.decoder_device not in ("cpu", "mps", "cuda", "flagos", "auto"):
            raise ValueError("decoder_device must be cpu, mps, cuda, flagos or auto")
        if self.effect_backend not in ("numpy", "flaggems"):
            raise ValueError("effect_backend must be numpy or flaggems")
        if self.decoder_device != "cpu" and self.matching_backend != "native":
            raise ValueError(f"{self.decoder_device} requires native matching")
        if type(self.decoder_pipeline) is not bool or (
            self.decoder_pipeline and self.decoder_device == "cpu"
        ):
            raise ValueError(
                "decoder_pipeline must be boolean and requires mps, cuda, flagos or auto when enabled"
            )
        if (
            type(self.sampling_workers) is not int
            or not 0 <= self.sampling_workers <= 32
        ):
            raise ValueError("sampling_workers must be an integer from 0 to 32")
        if self.sampling_kernel not in ("torch", "triton") or (
            self.sampling_kernel == "triton" and self.sampling_device != "cuda"
        ):
            raise ValueError(
                "sampling_kernel must be torch or triton with CUDA sampling"
            )
        if self.sampling_device not in ("cpu", "cuda"):
            raise ValueError("sampling_device must be cpu or cuda")
        if self.sampling_device == "cuda" and (
            self.decoder_device != "cuda"
            or self.sampling_workers
            or self.effect_backend != "numpy"
            or not self.direct_four
            or (
                (self.adaptive or self.target_width is not None)
                and self.decoder_devices is None
            )
            or self.checkpoint is not None
            or self.direct_refine
        ):
            raise ValueError(
                "CUDA sampling_device requires CUDA decoding, directed budgets, default effects and no CPU sampling workers, direct anchor indices or checkpoints. Adaptive sampling requires decoder_devices"
            )
        if self.sampling_workers and not self.direct_four:
            raise ValueError("sampling_workers requires directed sampling")
        if self.decoder_devices is not None:
            if (
                self.decoder_device != "cuda"
                or self.effect_backend != "numpy"
                or not self.direct_four
            ):
                raise ValueError(
                    "decoder_devices requires cuda, NumPy effects and directed sampling"
                )
            _validate_devices(self.decoder_devices)
