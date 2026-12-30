"""Single-writer, per-site snapshots for the sharded sweep diagnostic."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import torch

from flagquantum.simulation.mps.u1_storage import SweepStorage


class Checkpoint:
    """Publish a cursor only after every rank has saved its changed sites."""

    def __init__(
        self,
        root: Path,
        env: SweepStorage,
        rng: torch.Generator,
        settings: dict[str, object],
    ):
        self.root = root
        self.env = env
        self.rng = rng
        self.settings = settings
        self.mesh = env.mesh
        self.step = 0
        self.history: list[dict[str, float]] = []
        self.versions = [0] * env.state.n_qubits
        self.counts: dict[str, int] = {}
        self.iterations = [0]
        self.peaks = [0, 0]
        self.residual = self.loss = 0.0
        self.peak = env.state.max_bond
        self.collective_io(lambda: root.mkdir(parents=True, exist_ok=True))

    def collective_io(self, action: Callable[[], object]) -> None:
        """Forward local filesystem errors before another worker enters a transfer."""
        failure = None
        try:
            action()
        except Exception as exc:
            failure = exc
        if self.mesh.sum(
            self.mesh.like.new_tensor(int(failure is not None), dtype=torch.int64)
        ).item():
            raise RuntimeError(
                "Checkpoint I/O failed on at least one rank"
            ) from failure

    def _path(self, step: int, name: str) -> Path:
        return self.root / f"{step}-{self.mesh.rank}-{name}.pt"

    def _write(self, path: Path, value: object) -> None:
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)

    def save(self, step: int, site: int) -> None:
        env = self.env
        previous = self.step
        changed = [site, site + 1] if previous else list(range(env.state.n_qubits))
        versions = self.versions.copy()

        def stage() -> None:
            for j in changed:
                versions[j] = step
                # Reuse the host snapshot between windows. Updating the dict
                # also releases device tensors held by the preceding split.
                blocks = env.state.blocks[j]
                for key, value in blocks.items():
                    blocks[key] = value.detach().cpu().contiguous()
                self._write(self._path(step, str(j)), blocks)
            self._write(
                self._path(step, "state"),
                dict(
                    step=step,
                    history=self.history,
                    rank=self.mesh.rank,
                    settings=self.settings,
                    versions=versions,
                    owners=env.owners,
                    sites=env.sites,
                    bonds=env.state.bonds,
                    rng=self.rng.get_state(),
                    counts=self.counts,
                    iterations=self.iterations,
                    peaks=self.peaks,
                    residual=self.residual,
                    loss=self.loss,
                    peak=self.peak,
                ),
            )

        self.collective_io(stage)

        def sync_directory() -> None:
            fd = os.open(self.root, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

        def publish() -> None:
            if self.mesh.rank == 0:
                sync_directory()
                tmp = self.root / "latest.tmp"
                with tmp.open("w") as stream:
                    json.dump(dict(step=step, settings=self.settings), stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                tmp.replace(self.root / "latest.json")
                sync_directory()

        self.collective_io(publish)

        def prune() -> None:
            if previous:
                for j in changed:
                    self._path(self.versions[j], str(j)).unlink(missing_ok=True)
                self._path(previous, "state").unlink(missing_ok=True)

        self.collective_io(prune)
        self.versions = versions
        self.step = step

    def restore(self, total: int) -> None:
        env = self.env

        def read() -> None:
            manifest = json.loads((self.root / "latest.json").read_text())
            step = manifest["step"]
            n = env.state.n_qubits
            if manifest["settings"] != self.settings or not 1 <= step <= total:
                raise ValueError("Incompatible sweep checkpoint")
            data = torch.load(
                self._path(step, "state"), map_location="cpu", weights_only=True
            )
            if (
                data["step"] != step
                or data["rank"] != self.mesh.rank
                or data["settings"] != self.settings
            ):
                raise ValueError("Incompatible rank checkpoint")
            self.history = data.get("history", [])
            completed = step // (2 * (n - 1))
            if len(self.history) != completed and not (
                "history" not in data and step == 2 * (n - 1)
            ):
                raise ValueError("Checkpoint sweep history does not match cursor")
            self.versions = data["versions"]
            env.state.bonds, env.owners, env.sites = (
                data["bonds"],
                data["owners"],
                data["sites"],
            )
            if len(env.state.bonds) != n + 1 or any(
                len(v) != n for v in (self.versions, env.owners, env.sites)
            ):
                raise ValueError("Invalid layout length")
            for j, version in enumerate(self.versions):
                if not isinstance(version, int) or not 1 <= version <= step:
                    raise ValueError("Invalid site version")
                site = torch.load(
                    self._path(version, str(j)), map_location="cpu", weights_only=True
                )
                if any(v not in range(self.mesh.size) for v in env.owners[j].values()):
                    raise ValueError("Invalid checkpoint rank")
                expected = {k for k, v in env.owners[j].items() if v == self.mesh.rank}
                if set(site) != expected or env.owners[j].keys() != env.sites[j].keys():
                    raise ValueError("Invalid shard ownership")
                for k, x in site.items():
                    q, p = k
                    shape = (env.state.bonds[j][q], env.state.bonds[j + 1][q + p])
                    if (
                        x.dtype != self.mesh.like.dtype
                        or x.shape != shape
                        or env.sites[j][k] != shape
                    ):
                        raise ValueError("Invalid shard shape or precision")
                # SweepStorage routes just the requested blocks to the device.
                env.state.blocks[j] = site
                del site
            self.rng.set_state(data["rng"])
            self.counts, self.iterations, self.peaks = (
                data["counts"],
                data["iterations"],
                data["peaks"],
            )
            self.residual, self.loss, self.peak = (
                data["residual"],
                data["loss"],
                data["peak"],
            )
            self.step = step

        self.collective_io(read)
        self.mesh.agree(
            (
                self.step,
                self.history,
                self.versions,
                env.state.bonds,
                env.owners,
                env.sites,
            )
        )
        env._record()
