# Unified dynamics planning

A single stable root namespace, `fq.dynamics`, exposes DQME, BosonicBath,
drude_lorentz, DQMEPlan and DQMEResult. The first two records belong to Core.
The bath builder and propagation belong to Simulation. Runtime prepares the
request and returns an in-process plan holding live tensors.

`fq.plan(model, initial_state=..., times=..., outputs=..., options=...)`
accepts the optional integration method and solve tolerance for DQME only.
A DQME request requires both initial state and grid. Circuit noise, shots and
remote dispatch are outside this workflow. `fq.run(plan)` accepts a prepared
DQMEPlan without overrides and returns DQMEResult. A physical model alone
does not define a trajectory. Existing circuit inputs and serialized plan
schemas retain their meanings. Existing runtime.evolution.dqme callers share
the same planner and solver. No root solver-specific functions are added.

The public API snapshots track this addition on top of the runtime-input
signature. Prior circuit, synthesis and execution-input records remain intact.
