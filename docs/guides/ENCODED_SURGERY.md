# An ideal encoded CNOT and a missed readout error

Run these commands from a source checkout with the Stim extra and pytest.
The [example](../../examples/qec/encoded_surgery.py) uses FlagQuantum code
definitions and the QEC sampler with Stim 1.16 projective measurements.
It is a local CPU reference (single_device_fast_path). It adds no SDK API.

```sh
python -m examples.qec.encoded_surgery
python -m pytest -q tests/qec/test_encoded_surgery.py
```

The input is logical plus on control and logical zero on target.
After CNOT, both Bell stabilizers have expectation +1. The sampler reports
flips relative to its noiseless reference. The independent tableau check
fixes the absolute signs.

| Auxiliary Z readout | Shots | Final detector events | ZZ flips | XX flips |
|---|---:|---:|---:|---:|
| Ideal | 64 | 0 | 0 | 0 |
| Always inverted | 64 | 0 | 64 | 0 |

An inverted readout changes a logical X correction. It commutes with all
output code checks and reverses the Bell ZZ sign. Every shot is retained.
This deterministic counterexample rules out a single-fault tolerance claim.
It does not estimate an error rate.

## Protocol and record order

Each distance-three patch uses local index 3y+x. Control, auxiliary plus and
target start at offsets 0, 9 and 18. The logical Z representative is the
first row and logical X is the first column. Qubits 27 through 29 form a
reusable bridge. These 30 wires exclude any check extraction ancillas.
Initialization uses ideal stabilizer states.

For ZZ, stack patch A over patch B, initialize the bridge in plus, and
project four commuting Z products. The subscripts below are local indices.

| Record | A | Bridge | B |
|---|---|---|---|
| 0 | 6,7 | 0,1 | |
| 1 | 8 | 2 | |
| 2 | | 0 | 0 |
| 3 | | 1,2 | 1,2 |

Multiplying the four checks cancels every bridge factor and gives the
bottom Z row of A times the top Z row of B. These represent logical ZZ
on the code space. Bit 1 denotes eigenvalue minus one. XOR the four bits
to obtain parity. Equal computational inputs give zero, unequal inputs
give one. Individual seam bits carry additional random gauge outcomes.

Split by reading the bridge in X order 0,1,2, giving bits u,v,w. Apply Z
on A8 for v XOR w and on B1,B2 for u XOR v. These clear the two truncated
X check signs. Apply logical Z on B for u to restore the conjugate logical
correlation through bridge column zero. XX exchanges X and Z and rotates
each patch by (x,y) to (2-y,x). Reset the bridge before reuse.

For CNOT measure ZZ on control and auxiliary (p), then XX on auxiliary
and target (q), then auxiliary logical Z (r). In the 15-bit record p uses
bits 0–3, q uses 7–10 and r uses 14. Apply target X for p XOR r and control
Z for q. All corrections are applied immediately. No pending frame survives.

## Verification boundary

The [tests](../../tests/qec/test_encoded_surgery.py) exhaust 128 outcomes
for each complementary input (++ for ZZ and 00 for XX). Each next bit is
unbiased given its predecessors. Each branch therefore has weight 1/128.
Tests check both patches and the conjugate correlation after the split.
A separate test entangles the two inputs with reference qubits and checks
the four CNOT Pauli images over 96 samples covering all eight logical
feedback triples. This is sampled coverage of the composed gate.

The example rejects overlapping or unknown patch offsets, unsupported
bases and unknown input labels. Only the fixed distance-three layout is
implemented. There is no circuit-level syndrome schedule, repeated noisy
extraction, time-boundary decoding, magic-state injection or hardware run.

## Correcting isolated readout flips

Run `python -m examples.qec.surgery_readout` with Stim and the compiled
Sparse Blossom extension. This second example retains ideal projections
and gates. Each of the 15 measurements is repeated three times before
moving to the next observable. These 45 results yield 30 temporal detectors.
No shot is discarded. The original single-readout example remains available.

For outcomes a,b,c the detector pair is (a XOR b, b XOR c). In the live
tableau simulation only 01 flips the last bit before conditional gates,
equivalent to majority vote. The last auxiliary readout occupies slots
42 through 44. A flip anywhere in that triple is corrected. Two flips
produce the wrong majority. Three flips evade both temporal checks.
Tests inject one fault at each of the 45 locations, check its exact detector
pattern and verify both output patches and all four reference correlations.

The offline experiment uses the last raw bit for each conditional operation.
Sparse Blossom predicts the final Bell observable flips from the temporal
detectors on those same shots. This corrects the reported observables only.
With independent 1% record flips, seed 42, Stim 1.16 and one batch of 10,000
shots, 1,045 shots had either Bell parity wrong before matching and 35 after.
Counts can vary with the sampler version and batch partition. These are
observations for the stated noise model. Neither experiment protects against
faulty gates, data errors or correlated measurement failures. The next step
is to model ancilla-mediated extraction and test fault propagation.
