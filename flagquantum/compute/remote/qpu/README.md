# Remote QPU

This package adapts externally controlled quantum processors. It owns backend
discovery, provider credentials, task submission, status, cancellation and
result decoding. Compiler passes, deployment-package construction, simulation
and numerical post-processing remain in their owning domains.

Use the categorized public entry point:

```python
from flagquantum.compute.remote.qpu import QuafuProvider

provider = QuafuProvider()
devices = provider.list_devices()
for device in devices:
    print(device.name, device.n_qubits, device.metadata.get("limits"))
```

Expected result: discovery returns FlagQuantum-owned backend profiles populated
from the official `quafu-sdk`; SDK-native objects do not cross the provider
boundary. Discovery and calibration are read-only and credential-free.

For the shortest supported user path, let the public runtime own the complete
compile, pre-submission validation, submission, wait, and result sequence:

```python
import flagquantum as fq

circuit = fq.Circuit(2).h(0).cx(0, 1)
result = fq.run(
    circuit,
    target="quafu:Baihua",
    shots=1024,
)
print(
    result.provenance["task_id"],
    result.provenance["service_compiler"],
    result.counts[0],
)
```

Expected result: the task lifecycle runs through `quafu-sdk`, provenance names
the `qiskit` service compiler, and counts remain in FlagQuantum logical-qubit
order. Set `QUAFU_API_KEY` before submission; FlagQuantum never starts an
interactive SDK login.

Run [`examples/remote/quafu_bell.py`](../../../../examples/remote/quafu_bell.py)
after setting `QUAFU_API_KEY`. Logical, QSteed-compiled, Twin, collection,
status, result, cancellation, and restore paths all use the SDK. They never
fall back to the retired SQC or FlagQuantum-owned Task API transports. Use
`QuafuProvider` directly only for backend discovery or an advanced
package-oriented workflow.

`QuafuProvider` accepts an already compiled deployment package or precompiled
OpenQASM with an explicit physical-qubit mapping. `AmazonBraketProvider`
adapts an `AwsDevice` and provides a non-submitting `dry_run()` before task
creation. `AzureQuantumProvider` adapts one QDK workspace target, compiles a
sealed OpenQASM 3 deployment package to QIR, and normalizes returned counts or
probabilities. Generic HTTP transport components support concrete provider
adapters; they are not a separate execution product.

The Azure route needs the optional Microsoft QDK client, and nothing else in
FlagQuantum does. It is opt-in, so a default install stays without it:

```bash
python -m pip install -e '.[azure]'   # adds qdk[azure]
```

Only a real run reaches an Azure workspace; the offline provider tests pass a
fake workspace and target and never read a credential. Azure configuration is
required at that point and not before, through environment-owned values:

```bash
export AZURE_QUANTUM_RESOURCE_ID="<workspace-resource-id>"
export AZURE_QUANTUM_TARGET_QUBITS="<authoritative-target-width>"
```

```python
import flagquantum as fq

result = fq.run(
    fq.Circuit(2).h(0).cx(0, 1),
    outputs=fq.counts(),
    target="azure:quantinuum.qpu.h2-1",
    shots=100,
)
```

This route currently supports full-register counts only. It rejects unsupported
outputs, physical-qubit mappings, and missing target-width evidence before
creating a cloud job. Use `AzureQuantumProvider.dry_run()` directly when an
application needs a non-submitting package preview.

## Reading a vendor device declaration

`IonQProvider`, `QuantinuumProvider` and `IQMProvider`
share one reader for a vendor's own device listing. Width, native gate set and
connectivity are the vendor's declared facts: a listing that omits or mistypes
one of them is refused with a message naming the vendor and the fact, and the
adapter never supplies a default width, gate set or topology.

```python
import flagquantum as fq
from flagquantum.runtime import create_deployment_package
from flagquantum.compute.remote.qpu import IQMProvider, iqm_backend_profile

profile = iqm_backend_profile(
    {
        "name": "IQM Garnet",
        "qubits": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
        "connectivity": [[0, 1], [1, 2]],
        "gates": ["PRX", "CZ"],
    }
)
circuit = fq.Circuit(2).h(0).cx(0, 1)
package = create_deployment_package(
    circuit, backend=profile, shots=100, qasm_version=3.0
)
preview = IQMProvider().dry_run(package)  # validates locally, creates no job
```

What each adapter does with connectivity differs, and the difference is a
property of the hardware rather than of the adapter. IQM publishes a real
lattice, so its declared couplings become the profile's `CouplingMap`.
Trapped-ion devices (IonQ, Quantinuum) are all-to-all, so the profile carries no
coupling map unless the listing states one; it does not invent a complete graph.

The generic NeutralAtomProvider and register profile factory were retired under
[proposal 082](../../../../docs/development/API_CHANGE_PROPOSAL_082_REMOTE_PROVIDER_BOUNDARY.md).
Local atom geometry and timed controls belong to Core's experimental
RydbergProgram; see [the construction example](../../../../examples/circuits/rydberg_program_geometry.py).
A concrete neutral-atom cloud adapter must name its actual service, supported
program subset and task/result protocol. No such submission path is currently
implemented. Braket's existing circuit adapter does not imply AHS support.

No adapter claims hardware-identical behaviour, and no adapter is tested against
a live provider. The offline provider tests use fake listings and fake
transports; reaching a real device additionally needs a vendor account, and the
evidence that a vendor accepted a job can only come from a real submission.

Change high-level remote `fq.run` workflows in `execution.py`; change each
provider's transport and task lifecycle behavior in its provider module.

Follow the [Quafu guide](../../../../docs/guides/QUAFU_BACKEND.md) for the complete
compile, map, submit and result path. A provider adapter must preserve task and
deployment identity and must not silently retry an ambiguous submission.

Run the offline provider checks from the repository root:

```bash
python -m pytest tests/test_amazon_braket_provider.py \
  tests/test_azure_quantum_provider.py tests/test_cloud_providers.py \
  tests/test_quafu_calibration.py tests/unit/test_hardware_provider_roster.py \
  tests/team/remote/test_quafu_user_path.py -q
```

Run [`examples/remote/provider_roster.py`](../../../../examples/remote/provider_roster.py)
for the shortest end-to-end path through declaration reading and offline
preflight. It contacts no provider and needs no credentials.

## IBM Executor

Bind an IBM target for `fq.compile` and `fq.run` using a current capability
snapshot for the qualified device and calibration.

```python
import json
import os
from pathlib import Path

import torch

import flagquantum as fq
from flagquantum.compute.remote.qpu import ibm_executor_target
from flagquantum.core.target_capabilities import TargetCapabilitySnapshot

static_snapshot = TargetCapabilitySnapshot.from_dict(
    json.loads(Path("qualified-static-target.json").read_text())
)
with ibm_executor_target(
    "ibm_fez",
    token=os.environ["IBM_QUANTUM_IAM_TOKEN"],
    service_crn=os.environ["IBM_QUANTUM_CRN"],
    static_snapshot=static_snapshot,
) as target:
    circuit = fq.Circuit(2, dtype=torch.complex128).h(0).cx(0, 1)
    compiled = fq.compile(circuit, target=target)
    result = fq.run(circuit, target=target, outputs=fq.counts(), shots=256)
```

Match the circuit dtype to `precision.effective_dtype` in the static snapshot.
Set `dynamic_snapshot` for mid-circuit measurement and feed-forward. If both
snapshots are supplied, they must refer to the same calibration. Select
`region="eu-de"` for a service instance in that region. Entering the context
reads device configuration, calibration and status. A call to `fq.run` submits
the physical program. The compiler, QPY writer and result reader use
FlagQuantum and the standard-library transport. Qiskit and Cirq are optional
comparison tools for this route.

### Exporting an IBM capability snapshot

The qualification tool can attach a passing probe to an operator-supplied
capability snapshot. Supply the device version, calibration ID, topology and
operation facts in that snapshot. The probe attests the observed transport and
readback for its execution mode. The supplied capability facts and validity
window remain in force.

Before queuing the probe, run a read-only check against the capability file:

```bash
python tools/validation/qualify_ibm_executor.py check \
  --backend ibm_fez --calibration-id "$IBM_CALIBRATION_ID" --mode static \
  --capabilities device-capabilities.json
```

With `--capabilities`, both `check` and `submit` exercise the public
`fq.run` compiler, artifact verification, and Executor request encoding before
the probe is submitted. The preview uses the observed calibration and compares
the encoded QPY with the probe. It does not send an execution request. Use
`--mode dynamic` with a snapshot declaring the required feed-forward and
classical readback capabilities.

After the probe journal is complete, run:

```bash
python tools/validation/qualify_ibm_executor.py snapshot \
  --journal device-probe.json --capabilities device-capabilities.json \
  --output qualified-static-target.json
```

The command reads the calibration and the existing job again, verifies the
physical probe and result rows, checks the public execution request, and
writes a new snapshot. Use that file as `static_snapshot` or `dynamic_snapshot`
according to the probe mode. Binding checks the mode, service instance, region
and calibration metadata again.

A static circuit with a terminal sampling or counts request can be compiled
separately and serialized using `CircuitIR.to_json()`. Pass the restored
`CircuitIR` to `fq.run` under the matching qualified snapshot. FlagQuantum
checks the physical result against the original source and selected layout
before submitting, and returns the measurement in the requested logical order.
Within the same binding, the latest verified static result is reused if its
contents still match. A different binding recompiles the original source.
Every execution still checks the capability snapshot and verifies the device
artifact and readout.
For a circuit without a measurement request, `fq.compile` returns a unitary
with restored wire order.

A dynamic `CircuitIR` can also be passed to `fq.compile(circuit, target=target)`
inside the context. Pass `target_qubits` to `fq.compile` or `fq.run` to set the
initial physical placement in logical qubit order. The compiler records that
placement in the receipt and routes branches back to their caller's layout. The returned physical circuit includes the initial layout,
logical readout order, branch traces and source under
`org.flagquantum.target-feedback-compilation-v1`. Compilation does not submit a
job. Within the same binding, the compiler can reuse its last verified
dynamic result when the circuit contents still match. A different binding
replays native compilation before it can reuse the result. Provider
validation and result decoding still run on every execution.
