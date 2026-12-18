# Encoded surgery internals

Use [flagquantum.experimental.qec](../../experimental/qec.py) from applications.
The private packages below own implementation details. Import a concrete module
inside this tree to avoid loading unrelated backends through the public API.

| Package | Start here | Responsibility |
| --- | --- | --- |
| planning | [schedule](planning/schedule.py), [selection](planning/selection.py) | Lower circuits, validate plans and compare candidate designs. |
| execution | [vm](execution/vm.py), [runtime](execution/runtime.py) | Execute a timed plan or evolve dense trajectories with factory and feedback timing. |
| decoding | [precompile](decoding/precompile.py), [events](decoding/events.py) | Visit guarded branches and decode sampled events against the nominal model. |
| sampling | [importance](sampling/importance.py), [adaptive](sampling/adaptive.py) | Fit proposals on pilot shots, run independent trials and measure output errors. |
| certification | [triples](certification/triples.py), [fourth order](certification/fourth_order.py) | Prove low orders and identify the combinations that still require sampling. |
| estimation | [strata](estimation/strata.py), [orders](estimation/orders.py) | Partition probability mass, allocate shots and report bounds across orders. |
| accelerators | [matching](accelerators/matching.py), [device sampling](accelerators/device_sampling.py) | Select and execute device kernels, manage workers and fallbacks. |
| cache | [management](cache/management.py), [cache state](cache/cache_state.py) | Account for memory and disk caches, coordinate publication and retire records. |

## Review invariants

- Keep static planning available without NumPy or Stim. Numerical exports load
  on demand. Keep type-checking imports, runtime lookup and public names aligned.
- Draw one seed per candidate in sorted grid order, including over-budget rows.
  Keep the full grid size in the simultaneous interval calculation.
- Use the same factory and random stream across a trajectory. Apply conditional
  corrections and their delays only to the shots that request them.
- Keep the pilot and evaluation random streams separate. Share prepared laws
  within one estimate, and accumulate moments separately for each trial.
- Locate the package root for isolated child processes from the installed
  package. The depth of a private implementation module can change.

See the [guide](../../../docs/guides/ENCODED_SURGERY.md) and
[estimator walkthrough](../../../docs/guides/ENCODED_SURGERY_SAMPLING.md).
