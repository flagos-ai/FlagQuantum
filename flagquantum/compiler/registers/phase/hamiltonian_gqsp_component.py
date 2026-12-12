# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Root order follows locked Qualtran v0.7.0 HamiltonianSimulationByGQSP.

"""Compose owned PREPARE, GQSP and exact PREPARE erasure calls."""

from flagquantum.core.types.signatures import Signature

from ....core.ir.program import ProgramRecord
from ..component_adjoint import adjoint_component_calls
from ..component_builder import ComponentProgramBuilder
from ..component_graph import _collections, _elements
from ..primitives.always_component import always_component_program


def retained_hamiltonian_gqsp_pair(
    processor_pair: tuple[ProgramRecord, ProgramRecord],
    prepare_pair: tuple[ProgramRecord, ProgramRecord],
    *,
    junk_names: tuple[str, ...],
) -> tuple[ProgramRecord, ProgramRecord]:
    """Compose an exact unitary pair on caller-owned coherent junk.

    The inverse reverses the three stored calls using the supplied processor
    adjoint and PREPARE pair. It keeps the same junk ports in both directions,
    allowing repeated controlled powers without an intervening clean free.
    The child owners remain responsible for the numerical inverse contracts.
    """
    processor, inverse_processor = processor_pair
    prepare, unprepare = prepare_pair
    if (
        not processor.functions
        or not inverse_processor.functions
        or inverse_processor.functions[0].registers != processor.functions[0].registers
    ):
        raise ValueError("Hamiltonian processor pair requires identical THRU ports")
    forward = hamiltonian_gqsp_component_program(
        processor, prepare, unprepare, junk_names=junk_names, retain_junk=True
    )
    prepared = always_component_program(
        prepare,
        entry=prepare.functions[0].name,
        name=prepare.functions[0].name + "_always",
    )
    unprepared = always_component_program(
        unprepare,
        entry=unprepare.functions[0].name,
        name=unprepare.functions[0].name + "_always",
    )
    inverse = adjoint_component_calls(
        forward,
        (
            (prepared, unprepared),
            (processor, inverse_processor),
            (unprepared, prepared),
        ),
    )
    return forward, inverse


def hamiltonian_gqsp_component_program(
    gqsp: ProgramRecord,
    prepare: ProgramRecord,
    unprepare: ProgramRecord,
    *,
    junk_names: tuple[str, ...],
    retain_junk: bool = False,
) -> ProgramRecord:
    """Keep signal caller-owned and release only explicitly owned PREPARE junk.

    The supplied inverse must restore private junk on the accepted input domain.
    Composition records that lifetime; it does not prove numerical cleanup.
    Typed source declarations remain calls until their bodies are supplied.
    The source's Always wrappers remain explicit. Controlled composition still
    requires its own source-selected child owners.
    Retained junk becomes explicit caller-owned THRU storage, including its
    nonzero input sectors. Its initial zero state is a caller preparation,
    not an implicit allocation or a claim that the final junk is zero.
    """
    if type(retain_junk) is not bool:
        raise ValueError("Hamiltonian junk retention must be Boolean")
    modules = (gqsp, prepare, unprepare)
    if any(
        record.physical_context is not None or not record.functions
        for record in modules
    ):
        raise ValueError("Hamiltonian GQSP requires nonempty logical child Programs")
    ports = gqsp.functions[0].registers
    preparation = prepare.functions[0].registers
    if (
        ports is None
        or preparation is None
        or not Signature(ports).thru_registers_only
        or not Signature(preparation).thru_registers_only
        or unprepare.functions[0].registers != preparation
        or len(set(junk_names)) != len(junk_names)
    ):
        raise ValueError("Hamiltonian GQSP requires matching exact THRU preparation")
    outer = {register.name: register for register in ports}
    children = {register.name: register for register in preparation}
    if (
        not set(junk_names) <= children.keys()
        or set(junk_names) & outer.keys()
        or any(
            register.name not in junk_names and outer.get(register.name) != register
            for register in preparation
        )
        or any(children[name].dtype.classical_bits for name in junk_names)
    ):
        raise ValueError("PREPARE selection and private junk must have distinct owners")
    junk = tuple(register for register in preparation if register.name in junk_names)
    builder = ComponentProgramBuilder(
        Signature((*ports, *junk) if retain_junk else ports)
    )
    state = dict(builder.inputs)
    if not retain_junk:
        state.update(
            _collections(
                junk,
                (builder.allocate(dtype=r.dtype) for r in junk for _ in r.all_idxs()),
            )
        )
    prepared = always_component_program(
        prepare,
        entry=prepare.functions[0].name,
        name=prepare.functions[0].name + "_always",
    )
    unprepared = always_component_program(
        unprepare,
        entry=unprepare.functions[0].name,
        name=unprepare.functions[0].name + "_always",
    )
    for record, registers in (
        (prepared, preparation),
        (gqsp, ports),
        (unprepared, preparation),
    ):
        state.update(
            builder.call_program(
                record,
                {register.name: state.pop(register.name) for register in registers},
                entry=record.functions[0].name,
            )
        )
    if not retain_junk:
        for binding in _elements(state.pop(register.name) for register in junk):
            builder.free(binding)
    return builder.finalize(state)
