"""Exact detector error models for code-independent memory experiments.

A detector error model names every independent physical error mechanism by the
detectors and logical observables it flips. Construction is exact and does not
sample, and it has two routes. ``DetectorErrorModel.from_memory_circuit`` is the
circuit route, and ``dem_construction`` owns its engine: it enumerates the noise
locations a ``PhenomenologicalNoise`` record configures, drops the ones that flip
nothing at all, and merges the ones that flip the same detectors and observables.
``DetectorErrorModel.from_code_matrices`` is the matrix route: it reads a
parity-check matrix and a logical-operator matrix and derives the signatures
combinatorially, with nothing lowered or executed. The two routes describe
different experiments -- the matrix route is code capacity and has no terminal
data readout -- so their detector counts differ, and each is pinned to its own
stim transcription rather than to the other's.

A model may also arrive with two mechanisms on one signature, because stim's
text format allows it and this reader preserves what the text states. Merging is
therefore available to the caller as well, as
``DetectorErrorModel.merge_duplicate_mechanisms`` under a stated
``DemMergeRule``; construction states the same rule by default. The model's own
shape never depends on how many mechanisms a signature has, and the decoder is
what refuses to read an unmerged duplicate rather than quietly weighting a fault
by the cheaper of its parts.

A mechanism may also carry an error *id*, and mechanisms sharing an id are
mutually exclusive rather than independent: at most one of them fires in a shot.
That is how a correlated or decomposed mechanism is stated, and it is the one
thing about a model the parity matrices cannot express, because two columns of a
parity matrix are independent by construction. The id is a field of a mechanism's
own record, so the model carries it through every entry point unchanged and
refuses the statements that would drop it. ``dem_alternatives`` owns the reading
-- what a group means for a rate and for a draw, and what a group that does not
fit one shot earns -- and this module holds the field the reading is stated on.
Independent construction routes and stim text produce models with no ids,
which behave exactly as they did before the field existed. Gate-bound Pauli
mixtures retain their exclusive circuit-location groups.

The model is defined for Pauli noise only. It is built on the memory circuit
*without* in-circuit feedback, because the model describes the physical
noise-to-detection mapping that a decoder inverts; the compiled feedback layer
is what a decoder replaces.

Detector rates the model predicts are compared against rates sampled from the
circuit simulator by the tests, not by this module. The comparison shares the
injection helper with construction, so it does not independently re-derive the
signatures; what it tests is that mechanisms compose by XOR in the simulator and
that merging identical signatures yields the right marginals.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any

import torch

from flagquantum.core.noise import NoiseModel
from flagquantum.qec.circuits.memory import MemoryCircuit
from flagquantum.qec.codes import StabilizerCode
from flagquantum.qec.codes._compat import _retain_module
from flagquantum.qec.codes.matrices import CssCodeMatrices, css_code_matrices
from flagquantum.qec.dem.alternatives import (
    alternative_groups,
    fold_marginals,
    projected_ids,
    require_groups_fit,
    sample_groups,
    stated_ids,
)
from flagquantum.qec.dem.matrices import _code_matrix_entries
from flagquantum.qec.dem.text import (
    _DETECTOR_PREFIX,
    _OBSERVABLE_PREFIX,
    _parse_stim_text,
)
from flagquantum.qec.noise import PhenomenologicalNoise

if TYPE_CHECKING:
    from ..execution.dem_sampling import CompiledDemSampler


class DemMergeRule(str, Enum):
    """The rule that gives one prior to mechanisms sharing a signature.

    Two mechanisms are one fault to a decoder, which sees only whether their
    shared signature flipped and not how many mechanisms produced it. Which
    single prior stands for the pair is a modelling decision, so the caller
    states it rather than the merge assuming one.

    Attributes:
        INDEPENDENT_PARITY: The mechanisms are independent faults, so a shot
            flips the signature exactly when an odd number of them fire and the
            combined prior is the probability of that event. For two priors it
            is ``p1 + p2 - 2 * p1 * p2``, and the values fold left to right so a
            group of any size reduces the same way. This is the rule
            construction uses, it is exact, and it is closed on ``[0, 1/2)``:
            combining any number of mechanisms each below one half stays below
            one half, so a merged mechanism still has a finite matching weight.
        CLAMPED_LINEAR_SUM: The priors add and the total saturates at one,
            ``min(1, sum(p))``. This is a small-prior approximation for a caller
            combining priors that are already marginal, not the probability of
            any event: at ``0.1`` and ``0.2`` it gives ``0.3`` where the parity
            rule gives ``0.26``. It is not closed on ``[0, 1/2)``, so a merged
            prior may be one that no minimum-weight decoder can weight, and the
            merge does not hide that by clamping below the boundary.
    """

    INDEPENDENT_PARITY = "independent_parity"
    CLAMPED_LINEAR_SUM = "clamped_linear_sum"


def _combine_two(previous: float, probability: float, *, rule: DemMergeRule) -> float:
    """Fold one more prior into a signature's accumulated prior.

    The arithmetic of both rules lives here and nowhere else, so construction
    and :meth:`DetectorErrorModel.merge_duplicate_mechanisms` cannot drift apart
    on the formula. Each caller supplies its own fold order, which neither rule
    depends on: both are associative and commutative, so the orders agree up to
    floating-point rounding.
    """

    if rule is DemMergeRule.INDEPENDENT_PARITY:
        return previous * (1.0 - probability) + probability * (1.0 - previous)
    return min(1.0, previous + probability)


def _probability(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real probability")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be between zero and one")
    return normalized


def _count(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _error_id(value: int | None) -> int | None:
    """Normalize an error id, which is an opaque non-negative label.

    Two mechanisms are alternatives exactly when their ids are equal, so the
    value of an id is a label and not a quantity: ids are compared and never
    ordered or counted, and a caller may renumber a model without changing it.
    """

    if value is None:
        return None
    return _count(value, name="error id")


def _normalized_indices(values: Iterable[int], *, name: str) -> tuple[int, ...]:
    indices: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must contain integer indices")
        index = int(value)
        if index < 0:
            raise ValueError(f"{name} must contain non-negative indices")
        indices.append(index)
    return tuple(sorted(set(indices)))


@dataclass(frozen=True)
class DemError:
    """One error mechanism, the signature it flips, and what it excludes.

    A mechanism is an independent fault by default. Setting ``error_id`` states
    the opposite about a group of them: every mechanism carrying the same id is
    an alternative to the others, so at most one of them fires in a shot. An id
    says nothing about the signature, so a group may hold mechanisms with
    different signatures -- which is how a fault with several possible effects
    is stated -- and mechanisms with the same signature -- which is how one
    fault with several possible causes is stated. Both are correlations the
    parity matrices cannot carry, because two columns of a parity matrix are
    independent by construction.
    """

    probability: float
    detectors: tuple[int, ...] = ()
    observables: tuple[int, ...] = ()
    error_id: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "probability",
            _probability(self.probability, name="error probability"),
        )
        object.__setattr__(
            self,
            "detectors",
            _normalized_indices(self.detectors, name="error detectors"),
        )
        object.__setattr__(
            self,
            "observables",
            _normalized_indices(self.observables, name="error observables"),
        )
        object.__setattr__(self, "error_id", _error_id(self.error_id))
        if not self.detectors and not self.observables:
            raise ValueError(
                "an error mechanism must flip at least one detector or observable"
            )


@dataclass(frozen=True, eq=False)
class DemSample:
    """Sampled detector and observable flips from a detector error model.

    Equality compares the tensors by content, and instances are deliberately
    unhashable: the generated comparison would ask ``bool()`` of a tensor and
    the generated hash would not agree with a content comparison.
    """

    detectors: torch.Tensor
    observables: torch.Tensor

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DemSample):
            return NotImplemented
        return torch.equal(self.detectors, other.detectors) and torch.equal(
            self.observables, other.observables
        )

    @property
    def shots(self) -> int:
        """Number of sampled shots."""

        return int(self.detectors.shape[0])


@dataclass(frozen=True)
class DetectorErrorModel:
    """A detector error model over a fixed number of detectors and observables."""

    num_detectors: int
    num_observables: int
    errors: tuple[DemError, ...] = ()

    def __post_init__(self) -> None:
        detectors = _count(self.num_detectors, name="num_detectors")
        observables = _count(self.num_observables, name="num_observables")
        if detectors < 1:
            raise ValueError("a detector error model requires at least one detector")
        object.__setattr__(self, "num_detectors", detectors)
        object.__setattr__(self, "num_observables", observables)

        for error in self.errors:
            if not isinstance(error, DemError):
                raise TypeError("errors must contain DemError records")
        object.__setattr__(
            self,
            "errors",
            tuple(
                sorted(
                    self.errors,
                    key=lambda error: (
                        error.detectors,
                        error.observables,
                        error.probability,
                        error.error_id if error.error_id is not None else -1,
                    ),
                )
            ),
        )
        for error in self.errors:
            for index in error.detectors:
                if index >= detectors:
                    raise ValueError(
                        f"detector index {index} is outside the model shape"
                    )
            for index in error.observables:
                if index >= observables:
                    raise ValueError(
                        f"observable index {index} is outside the model shape"
                    )
        self._require_exclusive_groups_fit()

    def _require_exclusive_groups_fit(self) -> None:
        """Refuse a model whose alternatives cannot exclude one another.

        The reading of a group, and why a group that does not fit one shot is
        refused rather than renormalized, is
        :func:`flagquantum.qec.dem.alternatives.require_groups_fit`.
        """

        require_groups_fit(self.errors)

    @property
    def error_ids(self) -> tuple[int, ...] | None:
        """Return one error id per mechanism, or ``None`` if the model has none.

        This is the model's parallel id column in the sense upstream gives
        ``error_ids``: entry ``i`` is the id of mechanism ``i``, mechanisms
        sharing an id are alternatives rather than independent faults, and
        ``None`` -- upstream's ``nullopt`` -- denotes independent construction
        routes and the state stim's text always describes. The
        values are opaque labels and the vector is a numbering of them, so what
        is a fact about the model is the partition the vector induces;
        :func:`flagquantum.qec.dem.alternatives.projected_ids` states the rule.
        """

        return projected_ids(self.errors)

    def stated_error_ids(self) -> tuple[int, ...]:
        """Return the distinct error ids the mechanisms state, ascending.

        Empty exactly when the model is independent, which is the premise each
        refusal checks before it names the ids it would otherwise lose.
        """

        return stated_ids(self.errors)

    def exclusive_groups(self) -> tuple[tuple[int, ...], ...]:
        """Return the index groups of mechanisms that exclude one another.

        Only groups of more than one mechanism are returned, because a lone
        mechanism excludes nothing and grouping it would say otherwise, and a
        model that states no ids has no groups -- which is what makes the
        independent arithmetic the empty case of the exclusive arithmetic rather
        than a second path through it.
        """

        return alternative_groups(self.errors)

    def mechanisms_are_unique(self) -> bool:
        """Return whether no two mechanisms share a detector and observable pair.

        A mechanism's signature is the pair of its detector indices and its
        observable indices, each already normalized to ascending distinct
        indices by construction, so this is a comparison over the same GF(2)
        support a decoder reads. Two mechanisms with one signature are one fault
        to a decoder and two columns here.
        """

        signatures = [(error.detectors, error.observables) for error in self.errors]
        return len(set(signatures)) == len(signatures)

    def require_unique_mechanisms(self) -> None:
        """Fail unless every mechanism has a signature of its own.

        A decoder reads whether a signature flipped, not how many mechanisms
        produced it, so a model that keeps two mechanisms on one signature lets
        a caller state a fault twice and then weight it by whichever part it
        prefers. This is the check that turns that into a refusal a caller can
        act on.

        Raises:
            ValueError: Two mechanisms flip the same detectors and observables,
                naming the pair and the operation that resolves it.
        """

        seen: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        for position, error in enumerate(self.errors):
            signature = (error.detectors, error.observables)
            first = seen.setdefault(signature, position)
            if first != position:
                targets = " ".join(
                    [f"{_DETECTOR_PREFIX}{index}" for index in signature[0]]
                    + [f"{_OBSERVABLE_PREFIX}{index}" for index in signature[1]]
                )
                raise ValueError(
                    f"mechanisms {first} and {position} both flip {targets}; "
                    "merge_duplicate_mechanisms() states one prior for a shared "
                    "signature and is what a decoder needs"
                )

    def merge_duplicate_mechanisms(
        self, *, rule: DemMergeRule | str = DemMergeRule.INDEPENDENT_PARITY
    ) -> DetectorErrorModel:
        """Return the model with one mechanism per detector and observable pair.

        The merge is what makes a model a decoder can weight: the result states
        one prior for each signature, so no fault is represented twice. It is a
        merge and not a filter, so every signature the model holds survives and
        the model's shape is unchanged; only the number of mechanisms falls. A
        model that is already unique comes back equal to this one, and a
        mechanism alone on its signature keeps its probability bit for bit
        rather than being passed through the arithmetic. Merging is therefore
        idempotent, and because the model stores its mechanisms sorted the
        result does not depend on the order the mechanisms arrived in.

        Under the default rule the merge is marginal-preserving, not merely
        tidy: a detector's rate is ``(1 - prod(1 - 2p)) / 2`` over the
        mechanisms that touch it, and a merged group's prior is exactly the
        single ``p`` whose ``1 - 2p`` is that group's product, so every detector
        rate and every observable rate is unchanged. Sampling one merged
        mechanism is therefore the same distribution as sampling the group
        independently and asking whether an odd number fired. Under
        :attr:`DemMergeRule.CLAMPED_LINEAR_SUM` the rates do change, which is
        what makes that rule an approximation rather than another spelling of
        this one. What changes under either rule is the number of mechanisms
        and, for a caller that reads one weight per signature, those weights.

        The premise of both rules is that the mechanisms they combine are
        independent, so neither may be applied to a model that states otherwise.
        A model with error ids says at most one of a group fires, and combining
        two members of one group by either rule would invent a shot in which both
        did; the result would carry the same signatures, a plausible number of
        mechanisms and a different distribution, which is the one failure a
        caller cannot see from the shape. Such a model is refused rather than
        merged, and what such a model needs is an operation that folds a group
        under exclusivity, which this method is not.

        Args:
            rule: The rule that gives one prior to a shared signature. The
                default, :attr:`DemMergeRule.INDEPENDENT_PARITY`, is the exact
                probability that an odd number of the mechanisms fire.

        Returns:
            A model over the same shape with unique signatures.

        Raises:
            ValueError: ``rule`` is not one of the two stated rules, or a
                mechanism carries an error id.
        """

        selected = DemMergeRule(rule)
        stated = self.stated_error_ids()
        if stated:
            listed = ", ".join(str(value) for value in stated)
            raise ValueError(
                "merging states one prior for a shared signature by combining the "
                "mechanisms that hold it, which assumes they are independent, and "
                f"this model states the error ids {listed} and so states the "
                "opposite; a model with alternatives has no merge under either rule"
            )
        accumulated: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
        for error in self.errors:
            signature = (error.detectors, error.observables)
            previous = accumulated.get(signature)
            accumulated[signature] = (
                error.probability
                if previous is None
                else _combine_two(previous, error.probability, rule=selected)
            )
        return DetectorErrorModel(
            num_detectors=self.num_detectors,
            num_observables=self.num_observables,
            errors=tuple(
                DemError(probability=probability, detectors=key[0], observables=key[1])
                for key, probability in accumulated.items()
            ),
        )

    def detector_error_matrix(self) -> torch.Tensor:
        """Return the ``(num_detectors, num_errors)`` parity matrix.

        Entry ``[d, e]`` is one when error ``e`` flips detector ``d``. The
        orientation matches the stim ecosystem's detector error matrix.
        """

        matrix = torch.zeros((self.num_detectors, self.num_errors), dtype=torch.int8)
        for column, error in enumerate(self.errors):
            for index in error.detectors:
                matrix[index, column] = 1
        return matrix

    def observables_flips_matrix(self) -> torch.Tensor:
        """Return the ``(num_observables, num_errors)`` parity matrix.

        Entry ``[o, e]`` is one when error ``e`` flips observable ``o``.
        """

        matrix = torch.zeros((self.num_observables, self.num_errors), dtype=torch.int8)
        for column, error in enumerate(self.errors):
            for index in error.observables:
                matrix[index, column] = 1
        return matrix

    @property
    def error_rates(self) -> tuple[float, ...]:
        """Return one rate per mechanism, in the order of the matrices' columns.

        This is the model's parallel rate column in the sense upstream gives
        ``error_rates``: entry ``i`` is the rate mechanism ``i`` states, and the
        vector's length is :attr:`num_errors`, which is the column count of both
        :meth:`detector_error_matrix` and :meth:`observables_flips_matrix`, so a
        reader takes a column's support and that column's weight from one index
        rather than pairing a matrix with a list built separately.

        The rate reported is the mechanism's own and not the marginal rate of the
        detectors it touches: :meth:`detector_rates` and :meth:`observable_rates`
        are those, and the two quantities differ as soon as one target is touched
        by two mechanisms. A grouped model reports each member's own rate here for
        the same reason -- a group states which mechanisms are alternatives
        rather than rewriting what any one of them is worth -- so the vector is a
        column view and never a probability distribution over the model.

        With :attr:`error_ids` this is the whole column view: the rates say what
        each column is worth and the ids say which columns are alternatives
        rather than independent faults.
        """

        return tuple(error.probability for error in self.errors)

    def _marginal_rates(
        self, count: int, select: Callable[[DemError], tuple[int, ...]]
    ) -> torch.Tensor:
        """Return the exact marginal flip probability of ``count`` targets.

        :func:`flagquantum.qec.dem.alternatives.fold_marginals` states the
        arithmetic and why a group of alternatives is summed rather than composed
        by parity; this method only supplies the model's own fields.
        """

        return fold_marginals(self.errors, count, select)

    def detector_rates(self) -> torch.Tensor:
        """Return the exact marginal flip probability of every detector."""

        return self._marginal_rates(self.num_detectors, lambda error: error.detectors)

    def observable_rates(self) -> torch.Tensor:
        """Return the exact marginal flip probability of every observable."""

        return self._marginal_rates(
            self.num_observables, lambda error: error.observables
        )

    def compile_sampler(self, *, seed: int | None = None) -> CompiledDemSampler:
        """Prepare bounded independent-mechanism sampling and error replay.

        Error columns follow this model's canonical ``errors`` tuple. Stated
        error IDs refuse rather than losing their mutually exclusive semantics;
        use the existing ``dem_sampling`` route for those models. Preparation
        accepts the existing optional Stim 1.16.0 SDK or embedded build.

        Examples:
            >>> from importlib.util import find_spec
            >>> from flagquantum.qec import DemError, DetectorErrorModel
            >>> if find_spec("stim") is not None:
            ...     model = DetectorErrorModel(1, 0, (DemError(1.0, (0,)),))
            ...     rows, _, _ = model.compile_sampler(seed=7).sample(2)
            ...     assert rows.tolist() == [[True], [True]]
        """
        from ..execution.dem_sampling import _compile

        return _compile(self, seed)

    def dem_sampling(self, *, shots: int, seed: int | None = None) -> DemSample:
        """Sample ``shots`` shots by XORing the signatures that fired.

        Every mechanism is drawn independently per shot with its own
        probability. This is the model's own arithmetic, not the circuit
        simulator; the circuit-simulator comparison lives in the tests.
        """

        if isinstance(shots, bool) or not isinstance(shots, Integral):
            raise TypeError("shots must be a positive integer")
        if shots <= 0:
            raise ValueError("shots must be a positive integer")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral)
        ):
            raise TypeError("seed must be an integer or None")

        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(int(seed))

        detector_bits = torch.zeros((shots, self.num_detectors), dtype=torch.int8)
        observable_bits = torch.zeros((shots, self.num_observables), dtype=torch.int8)
        if not self.errors:
            return DemSample(detectors=detector_bits, observables=observable_bits)

        if self.exclusive_groups():
            return self._sample_exclusive_groups(
                generator=generator,
                detector_bits=detector_bits,
                observable_bits=observable_bits,
            )

        probabilities = torch.tensor(
            [error.probability for error in self.errors], dtype=torch.float64
        )
        fired = torch.rand(
            (shots, self.num_errors), generator=generator, dtype=torch.float64
        )
        fired = fired < probabilities
        for column, error in enumerate(self.errors):
            active = fired[:, column]
            for index in error.detectors:
                detector_bits[:, index] ^= active.to(torch.int8)
            for index in error.observables:
                observable_bits[:, index] ^= active.to(torch.int8)
        return DemSample(detectors=detector_bits, observables=observable_bits)

    def _sample_exclusive_groups(
        self,
        *,
        generator: torch.Generator,
        detector_bits: torch.Tensor,
        observable_bits: torch.Tensor,
    ) -> DemSample:
        """Sample one fault per group of alternatives.

        :func:`flagquantum.qec.dem.alternatives.sample_groups` draws a group once
        and lands the shot in one member's interval or in the left-over mass; this
        method only wraps the two bit tensors the caller owns. The id-free path
        stays in :meth:`dem_sampling`; its independent-model draws remain pinned
        against the circuit simulator.
        """

        sample_groups(
            self.errors,
            generator=generator,
            detector_bits=detector_bits,
            observable_bits=observable_bits,
        )
        return DemSample(detectors=detector_bits, observables=observable_bits)

    @classmethod
    def from_stim_text(
        cls, text: str, *, use_decomp_suggestions: bool = False
    ) -> DetectorErrorModel:
        """Build a model from stim's text representation of a detector error model.

        The shape comes from the ``detector`` and ``logical_observable``
        declarations. Reading the detector count off the largest index an error
        mentions would accept a text that had lost its trailing detectors, so a
        text without a ``detector`` declaration is refused by the constructor
        instead. The observable count is the exception: stim declares the
        observable exactly when no error mechanism references it, so the count
        falls back to the largest observable the errors name when no
        declaration states it. At most one of the two sources has anything to
        say, and a declared count always governs.

        ``shift_detectors`` offsets every detector index on the lines that
        follow it, in the declarations and in the error mechanisms alike, and
        successive shifts accumulate. Coordinates are accepted and discarded on
        both ``detector`` and ``shift_detectors``, because they carry geometry
        the model does not represent.

        An error line's signature is the symmetric difference of its targets, so
        a repeated target cancels. Stim writes ``^`` between the groups a
        composite mechanism decomposes into, and those groups are what
        ``use_decomp_suggestions`` decides about. Read the default way, the line
        is one mechanism flipping the symmetric difference of every target it
        names, and the groups are not retained, because a shot of the mechanism
        flips exactly that difference however the line groups it. Read the other
        way, each group becomes a mechanism of its own at the line's
        probability, which is the decomposition a matching decoder can use.

        The second reading is not an equivalent statement of the same model and
        is not offered as one: two components that each fire independently at
        probability ``p`` do not reproduce one mechanism at probability ``p``,
        and the caller that wants the components has asked for a graphlike
        approximation rather than for the distribution. It is also the reading
        under which the components can be weighted at all, which is why it
        exists. A line with no separator is the same model under either reading,
        and a component that flips nothing has no mechanism to become, so that
        line is refused with the combined reading named as the route that states
        it.

        A ``repeat <count> { ... }`` block is read by interpreting the block the
        number of times its count states, so the shape, the mechanisms and the
        accumulated ``shift_detectors`` offsets it produces are the ones its
        instructions produce in sequence. The count is a run of ASCII digits:
        ``repeat 0`` is legal and contributes nothing, while a signed or
        non-numeric count is refused rather than guessed. Blocks nest, and an
        inner block is drained inside the iteration that holds it. Reading a
        block is therefore an expansion, which is the one cost this reader pays
        that stim's own does not: stim keeps the block and expands it on demand.
        The model either reader produces is the same, which
        ``tests/qec/test_dem_stim_interop.py`` pins by parsing a text with its
        blocks and the same text with ``stim``'s ``flattened()`` form and
        requiring one model of the two.

        A ``#`` comment is cut at the ``#`` wherever it sits and runs to the end
        of its line, so a commented line states no instruction.

        What remains refused is a declaration that skips an index, an error
        mechanism that flips nothing, a closing brace with no block open, a block
        that never closes, and a malformed line. Every refusal names what it
        could not read rather than dropping the instruction, so a text carrying
        information this model cannot state fails closed instead of being read
        as a shorter model. One narrowing is deliberate rather than pending: the
        detector count comes from the ``detector`` declarations, so a text that
        states it only through its error targets -- ``error(0.1) D0``, which is
        what stim writes for a flat one-detector circuit -- is read as a model
        with no detector and refused by the model's own rule, where stim infers
        the count from the targets. Reading the count off the largest index an
        error names would accept a text that had lost its trailing detectors.
        A developer-time sweep of stim 1.16.0 over 240 detector error models --
        repetition-code and rotated-surface-code memory circuits, distances
        three, five and seven, rounds one, two, three, five and nine, noisy and
        noise-free, with and without decomposed errors -- parses all 240, sixty
        of which carry a block, agreeing with a re-read of the same text on the
        shape, on the error count, and on every
        ``(probability, detectors, observables)`` mechanism.

        The printed text is the interchange format, so the printed value is the
        one this reader states. What that costs depends on which side wrote the
        text. This package's ``to_stim_text`` writes a probability with
        ``repr``, the shortest decimal that reads back as the identical double,
        and it lost none of the twenty thousand draws in the pinned sweep.
        Stim's own printer writes at its stream precision, which follows the
        platform's ``long double``: nineteen significant digits where that type
        is the x86 80-bit extended one, so the Linux CI runners, and sixteen
        where it is a double, so arm64 macOS. Seventeen digits name a double
        uniquely, which makes the width the whole of the difference. At nineteen
        digits a reprint returned every one of the same draws unchanged; at
        sixteen about a quarter of them came back changed, by at most 5.4e-16
        relative, and that format bounds the drift at one part in 10**15. A
        caller comparing a model against text stim wrote therefore compares
        within that bound where the width is the narrower one, and needs no
        allowance where it is not; one comparing against this package's own text
        needs no allowance on either platform.
        ``tests/qec/test_dem_stim_text_precision.py`` reads the width off stim's
        own output and pins the digit count, the direction of the loss and the
        bound against it.
        """

        num_detectors, num_observables, entries = _parse_stim_text(
            text, use_decomp_suggestions=use_decomp_suggestions
        )
        return cls(
            num_detectors=num_detectors,
            num_observables=num_observables,
            errors=tuple(
                DemError(
                    probability=probability,
                    detectors=detectors,
                    observables=observables,
                )
                for probability, detectors, observables in entries
            ),
        )

    @classmethod
    def _merge_mechanisms(
        cls,
        entries: Iterable[tuple[float, tuple[int, ...], tuple[int, ...]]],
        *,
        num_detectors: int,
        num_observables: int,
    ) -> DetectorErrorModel:
        """Merge ``(probability, detectors, observables)`` entries into a model.

        Two mechanisms that flip the same detectors and the same observables are
        one mechanism to a decoder, which sees only their combined parity, so
        their probabilities combine by
        :attr:`DemMergeRule.INDEPENDENT_PARITY`. An entry whose signature is
        empty flips nothing at all, so it becomes no mechanism and is dropped
        here; a mechanism has to flip something to be one at all, so it could
        not be stored. Nothing counts the dropped entries: the model has no
        field for that count, and its shape comes from the caller's counts and
        from nowhere else.

        The fold runs over the caller's entries in the order given. Both rules
        are associative and commutative, so that order reaches the result only
        as floating-point rounding; the model then stores its mechanisms sorted
        by signature and probability, so the model a caller reads back does not
        depend on the order of the entries at all.
        """

        accumulated: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
        for probability, detectors, observables in entries:
            signature = (
                _normalized_indices(detectors, name="mechanism detectors"),
                _normalized_indices(observables, name="mechanism observables"),
            )
            if not signature[0] and not signature[1]:
                continue
            previous = accumulated.get(signature)
            accumulated[signature] = (
                probability
                if previous is None
                else _combine_two(
                    previous, probability, rule=DemMergeRule.INDEPENDENT_PARITY
                )
            )
        errors = tuple(
            DemError(probability=value, detectors=key[0], observables=key[1])
            for key, value in accumulated.items()
        )
        return cls(
            num_detectors=num_detectors,
            num_observables=num_observables,
            errors=errors,
        )

    @classmethod
    def from_memory_circuit(
        cls,
        circuit: MemoryCircuit,
        *,
        noise: PhenomenologicalNoise | NoiseModel,
        decompose_composite_faults: bool = False,
    ) -> DetectorErrorModel:
        """Build the exact model of every noise location a memory circuit has.

        Each location the stated record configures has its signature derived
        through the circuit's layouts. Round-boundary responses use the declared
        check geometry; gate-bound responses propagate parities through the
        lowered Clifford program, including measurements and resets. Neither
        route needs a dense statevector. Forced execution remains an independent
        small-system test reference. The record is
        what selects the placement grammar: a
        `~flagquantum.qec.PhenomenologicalNoise` names round boundaries and check
        readouts, and a `~flagquantum.core.noise.NoiseModel` names gates, whose faults
        then sit after the gate each rule matched and are enumerated once per
        round rather than once at a boundary. The three Pauli data families are
        locations here as they are on the matrix route: the record's own fields
        name them, an X fault is the forced ``X``, and the Z and Y faults are that
        Pauli conjugated by the ``h`` and ``sdg`` the circuit's source language
        carries, so they are forced as one fault at one rate rather than as two
        independent draws. A gate-bound record accepts the existing bit-flip
        and phase-flip channels and one-/two-qubit Kraus mixtures of Pauli
        products, including Y flips, biased mixtures and depolarization. Branches
        at one location are mutually exclusive and retain one ``error_id``;
        separate locations remain independent. Equal signatures within a
        location sum their disjoint probabilities, and invisible effects remain
        no-effect mass. Unsupported channels, readout/preparation attachments
        and faults after the last instruction are refused. Consumers unable to
        preserve error-id groups continue to refuse these models.

        ``decompose_composite_faults`` decides whether the Y family is read as
        one fault or as the X and Z faults it is the XOR of. Upstream states the
        same choice as ``dem_from_memory_circuit(..., decompose_errors=False)`` and
        documents it as handing the model to Stim, which is why no pairing rule
        exists in its sources to read. The rule here is read off the program
        instead; see :func:`~flagquantum.qec.dem.construction._memory_circuit_entries`
        for how a part is forced and why it is graphlike exactly where the
        single-Pauli fault at that location is. The two readings are not two
        encodings of one distribution, and the second is not offered as an
        equivalent statement: every detector's and observable's marginal rate is
        the same under both to floating-point rounding while the joint law is not.
        The matrix route has no such keyword deliberately: a part there spans two
        detector bands and still reaches four detectors at two rounds, so a name
        promising a graphlike model would state what that route cannot deliver.

        Raises:
            TypeError: If ``decompose_composite_faults`` is not a ``bool``.
            CapabilityError: If the record is gate-bound, since the option names
                the Y family of a round-boundary record.
        """

        from flagquantum.qec.dem.construction import _memory_circuit_entries

        if not isinstance(circuit, MemoryCircuit):
            raise TypeError("circuit must be a MemoryCircuit")
        if not isinstance(decompose_composite_faults, bool):
            raise TypeError("decompose_composite_faults must be a bool")
        grouped: tuple[DemError, ...] = ()
        if isinstance(noise, NoiseModel) and not decompose_composite_faults:
            from .circuit_noise import _circuit_noise_entries

            entries, grouped = _circuit_noise_entries(circuit, noise)
            num_detectors, num_observables = len(circuit.detectors), len(
                circuit.observables
            )
        else:
            num_detectors, num_observables, entries = _memory_circuit_entries(
                circuit,
                noise,
                decompose_composite_faults=decompose_composite_faults,
            )
        merged = cls._merge_mechanisms(
            entries,
            num_detectors=num_detectors,
            num_observables=num_observables,
        )
        if not grouped:
            return merged
        return cls(num_detectors, num_observables, merged.errors + grouped)

    @classmethod
    def from_code_matrices(
        cls,
        matrices: CssCodeMatrices,
        *,
        noise: PhenomenologicalNoise,
        num_rounds: int = 1,
    ) -> DetectorErrorModel:
        """Build the code-capacity model of a set of CSS generator matrices.

        The matrices are read directly rather than simulated, so an arbitrary code
        reaches a model without a circuit record standing for it: a code whose
        checks and logical operators are known as matrices needs no gadget, no
        qubit layout, and no statevector. See
        :func:`~flagquantum.qec.dem.construction._code_matrix_entries` for the row
        and column conventions and for the detector geometry, which is the
        code-capacity one and not the geometry
        :meth:`from_memory_circuit` reads off a circuit.

        The rates come from ``noise`` as they do on the circuit route: a data
        fault at a round boundary, and a syndrome bit flipped at a check's
        readout. Both routes carry all three Pauli data faults; the difference is
        what a fault's signature is read from. A circuit's detectors are laid out
        for the basis it measures in, so the circuit route reads a fault's
        signature off the program it forces and a Z fault is enumerated only in
        the rounds and at the qubits where it reaches a detector. Matrices have no
        such layout, so here a fault's signature is its support read against the
        matrices and every family is enumerated with the rate the record states
        for it. A per-element rate vector is read against these matrices, so the
        per-qubit vectors are indexed by column -- the code's own ``data_qubits``
        order -- and the per-check vector by row, Z-type checks first.
        """

        num_detectors, num_observables, entries = _code_matrix_entries(
            matrices, noise, num_rounds=num_rounds
        )
        return cls._merge_mechanisms(
            entries,
            num_detectors=num_detectors,
            num_observables=num_observables,
        )

    @classmethod
    def from_code(
        cls,
        code: StabilizerCode,
        *,
        noise: PhenomenologicalNoise,
        num_rounds: int = 1,
    ) -> DetectorErrorModel:
        """Build the code-capacity model of a code record.

        The code is read into its CSS generator matrices by
        :func:`~flagquantum.qec.css_code_matrices` and then into a model by
        :meth:`from_code_matrices`, so a code described by its checks and its
        logical observables reaches a detector error model in one call and without
        a circuit being written for it.
        """

        return cls.from_code_matrices(
            css_code_matrices(code), noise=noise, num_rounds=num_rounds
        )

    @classmethod
    def from_circuit(cls, circuit: Any, *, num_detectors: int) -> DetectorErrorModel:
        """Read a realization back into the model it stands for.

        This is the inverse of
        :func:`~flagquantum.qec.dem.circuit.circuit_from_detector_error_model`, and
        the two readings divide the work rather than duplicating it: a frame's
        branches say which detectors and observables a fault flips, and the
        masses the instruction declares say how often. The reading itself and its
        refusals live in
        :mod:`flagquantum.qec.dem.circuit`, which is where the meaning of a
        realization is stated; this method is the route to it from the class, so a
        model can be read back the way it was built.

        Args:
            circuit: A realization, or any program that normalizes to executable IR.
            num_detectors: How many of the circuit's qubits are detectors, because a
                qubit index does not say which side of the split it falls on.

        Returns:
            The model the realization stands for.
        """

        from flagquantum.qec.dem.circuit import detector_error_model_from_circuit

        return detector_error_model_from_circuit(circuit, num_detectors=num_detectors)

    def to_stim_text(self) -> str:
        """Render the model as stim text.

        One ``error(...)`` line per mechanism, with its detectors ascending and
        then its observables ascending, and the probability written with
        ``repr`` so the value survives the round trip. The declaration lines
        follow, one per detector and one per observable, so a model whose
        trailing detectors no error touches keeps its shape through a round
        trip. Every line, including the last, ends with a newline.

        The format has no way to say that two mechanisms exclude each other, and
        stim's reader has no field to put it in: upstream states that the ids a
        text is read into are always empty. A model that states an id therefore
        has no transcription here, and printing one would turn a correlated model
        into an independent one under the same probabilities, which is a
        different model rather than a rounded one. It is refused instead, and the
        refusal names the ids.

        Raises:
            ValueError: A mechanism carries an error id.
        """

        stated = self.stated_error_ids()
        if stated:
            listed = ", ".join(str(value) for value in stated)
            raise ValueError(
                "stim's detector error model text cannot state that mechanisms are "
                f"alternatives, and this model states the error ids {listed}; the "
                "format reads every error instruction as an independent mechanism, "
                "so printing this model would state a different one"
            )

        lines: list[str] = []
        for error in self.errors:
            targets = [f"{_DETECTOR_PREFIX}{index}" for index in error.detectors] + [
                f"{_OBSERVABLE_PREFIX}{index}" for index in error.observables
            ]
            lines.append(f"error({error.probability!r}) {' '.join(targets)}")
        lines.extend(
            f"detector {_DETECTOR_PREFIX}{index}" for index in range(self.num_detectors)
        )
        lines.extend(
            f"logical_observable {_OBSERVABLE_PREFIX}{index}"
            for index in range(self.num_observables)
        )
        return "".join(f"{line}\n" for line in lines)

    @property
    def num_errors(self) -> int:
        """Number of error mechanisms in the model.

        The count is of mechanisms and not of faults a decoder distinguishes: two
        mechanisms that share a signature are two here, and two that share an
        error id are two here, because both are two records.
        """

        return len(self.errors)


__all__ = ("DemError", "DemSample", "DetectorErrorModel")


_retain_module(
    "flagquantum.qec.dem",
    DemMergeRule,
    _combine_two,
    _probability,
    _count,
    _error_id,
    _normalized_indices,
    DemError,
    DemSample,
    DetectorErrorModel,
)
