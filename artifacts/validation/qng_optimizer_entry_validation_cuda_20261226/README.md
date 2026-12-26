# 100-step QNG optimizer-entry validation (HVA-B 4×2 c64, seed 11)

Three fresh processes, each with a fresh Triton cache, run the same 100 QNG
updates from the suite initial point (`lr=0.03`, `damping=1e-3`):

- `manual`: explicit `torch.autograd.grad` + `QNG.direction` + `theta - lr*direction`;
- `optimizer`: `QNGOptimizer(plan, lr=0.03).minimize(objective, theta, steps=100)`;
- `hybrid`: `optimize_hybrid(..., qng_plan=plan)` with a QNG stage of 100 steps.

Result:

| mode | setup s | elapsed s | final energy |
| --- | ---: | ---: | ---: |
| manual | 0.15 | 11.17 | -6.4641004 |
| QNGOptimizer | 0.14 | 9.60 | -6.4641004 |
| optimize_hybrid(qng_plan) | 0.15 | 11.50 | -6.4641004 |

- Final parameters are **bitwise identical** across all three modes.
- Manual and `optimize_hybrid` histories are bitwise identical (both record
  energy after each update). `QNGOptimizer.minimize` records the
  pre-update cost per step, so its shifted history matches the other two
  exactly; its final value is the same as the last manual energy.
- All runs captured a CUDA graph (`captured_graph=true`).
- The timing difference is evaluation count, not wrapper overhead: manual and
  hybrid evaluate the energy once more after each update to record post-update
  history (plus final); `QNGOptimizer.minimize` records the loss already
  computed for the gradient and evaluates once more only at the end.
- No QNG metric or solve is duplicated: all three paths call the same
  `QNG.direction` / `QNG.metric` implementation.

Data: `entry_validation_summary.json` and `entry_validation_*.json`.
