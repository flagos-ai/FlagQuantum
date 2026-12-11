# Native Triton CUDA statevector execution

The user proposed admitting the existing `backend="triton", device="cuda"`
combination independently of Torch-FL and FlagTree. This branch implements it as
an opt-in capability candidate. It does not change the public signatures,
defaults, option values or plan schema. API-owner review remains a merge step.

On NVIDIA CUDA, native PyTorch owns tensors and streams. Upstream Triton applies
ordered complex64 gate matrices and eligible forward gate groups. This route
shares the statevector executor, matrix VJP and numerical kernel bodies with
the existing Triton FlagOS implementation, specializing the load primitive.
FlagOS still requires Torch-FL, FlagTree and TLE loads.

The initial scope is static unitary statevector execution, one device, batch
size one, without noise or shots. The runtime retains first-order gradients and
serialized plan replay. An explicitly requested CUDA route fails when its
device or compiler is unavailable. It does not select Torch or FlagOS in its
place. Route metadata records the actual engine and compiler.
