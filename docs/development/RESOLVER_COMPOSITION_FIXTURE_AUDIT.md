# Complete composition fixture constructor group

The three constructors follow locked Qualtran v0.7.0
for_testing/with_decomposition.py at
bcb17bb25360ed68ce3bc084645db3e929799389, blob
9a790ef29cc344e2e48c4aaba341f81abf8e690d. The original test blob is
09f818c6f7a69b85adddfbe1965e6221d0eac430. Both direct atom dependency
blobs also match the immutable inventory.

Compiler formats owns constructor dispatch and validation. Existing
ComponentProgramBuilder owns calls, Split/Join, allocation and release.
The accepted atomic constructor owner supplies the X leaf. Helpers receive
root-scoped names. No test fixture or reference import enters native code.

| Constructor | Complete source graph |
| --- | --- |
| TestSerialCombo | One THRU reg bit, three tagged atom calls in source order |
| TestParallelCombo | Three-bit THRU reg, Split, three atom calls, Join |
| TestIndependentParallelCombo | Empty signature, three allocate/atom/free paths |

The constructor consumer reuses the accepted complete composition audit
including exact gates, operands, lifetime events, full complex tensors and
normal append on coherent inputs. Test-only alpha-renaming connects scoped
helper names to the existing provider's known atom labels. The native Program
is verified before this name adaptation. Unknown arguments and incompatible
signatures fail explicitly.

The independent source tensor projects each X-transformed zero state onto
zero, giving scalar zero. Raw physical binding instead executes three X gates
on the same released wire, leaving it in one. Existing evidence records both
effects separately. Release is not a numerical reset or a private-work-zero
certificate. This source fixture's synthetic model declares 300 T, while all
three actual graphs emit three X and zero T-family gates. Serial and parallel
need no work. Independent binding leases one physical work wire sequentially.
No measurement branch is introduced.

Joint constructor/composition/argument/trigonometric/original regression passes
103 cases with 15 original collection and protobuf warnings. Strict typing
covers both new Python files; Black, Ruff and Compiler scope pass. The direct
atomic dependency's architecture, IR/API checks are reused, with no protected
surface or cross-layer dependency added. Initial consumer failures were a
test tensor-provider name mismatch and passed after explicit alpha-renaming.

Q-0876 remains open for the broader catalogue. Original disconnected zero-port
occurrences omitted by serialized wire graphs remain a separate transport
boundary; depth-zero named constructor resolution supplies the graph here.
