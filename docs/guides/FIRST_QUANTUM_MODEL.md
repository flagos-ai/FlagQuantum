# Train your first two-output quantum model

Run the [complete Python example](../../examples/training/first_quantum_model.py)
from a checkout with FlagQuantum and CPU PyTorch installed. No dataset download,
cloud credentials or accelerator is needed.

```bash
python -m examples.training.first_quantum_model
```

On CPU the example prints approximately

```text
Initial loss 0.141379 | Final loss 0.000000
First gradient norm 0.343957
Parameter change norm 0.812006
```

The final loss rounds to six decimals. Both nonzero norms matter. A gradient
shows that the weights influence the loss. The parameter change confirms that
the optimizer actually applied updates.

## Follow the four examples through the model

1. Four input rows each contain an angle x. The circuit batch size matches the
   number of rows. The same two trainable angles a and b are used for every row.
2. The first Y rotation uses x + a. A controlled X copies the computational
   basis correlation to the second qubit. Its final Y rotation scales the
   second Z expectation by cos(b).
3. Selecting qubits (0, 1) returns four rows and two columns. The first column
   is cos(x + a), the second is cos(x + a) cos(b). The chosen target uses
   a = 0.4 and cos(b) = 0.5. Other equivalent angles can fit it too.
4. PyTorch computes the mean squared error for all eight predictions. Each of
   40 updates clears old gradients, differentiates the loss and steps SGD.
   The last loss is evaluated again after the last update.

## Try one change

Set the second initial angle to zero. Its gradient contains sin(b), so it can
stay at zero even when the model still has an error. Restore the nonzero
initial angle before comparing with the reference run. To diagnose a shape
error, check that the output has two columns and that the input batch size
matches the circuit. See the [module reference](../reference/FQ_MODULE.md)
for output shapes and backend restrictions.
