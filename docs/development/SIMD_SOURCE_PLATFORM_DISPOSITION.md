# Packed-word source and platform disposition

Reference: unchanged Kickmix revision
`9a0c11a4ee7697c082fbf8f2e1e8bf4a71fcb453`. The complete numerical owner is
Simulation `_packed_word`, using the existing bounded unsigned integer storage.
This is functional migration through FlagQuantum-owned representations. It does
not add original package names, a second value type or an ISA executor.

The user-approved G2 faithful-migration rule permits complete functional source
responsibilities to be accepted with unavailable platform certificates recorded
separately. No claim of AVX execution, acceleration, ABI compatibility or hardware
throughput follows from the decisions below. Current Rosetta feature inspection
reports SSE/SSE2 and no AVX/AVX2/AVX512 capability.

## K-0275: complete b256_avx.h

All fields, constructors, operators and diagnostic output were inspected. The
existing native owner supplies every numerical responsibility:

| Original responsibility | Native owner |
| --- | --- |
| BIT_SIZE, lane storage, zero/default value | Explicit width256, bounded unsigned integer and word_mask |
| from_u64s, u64, u32, from_u32_broadcast | pack_lanes, unpack_lanes and broadcast_u32 |
| bit, set_bit, non_zero, equality | Integer selection, set_word_bit, Boolean/equality |
| XOR/AND/OR, compound forms, inversion, clear/max | Integer operations and width mask with explicit reassignment |
| u64_add/u64_iadd/u32_add | add_lanes with independent lane wrap |
| u32/u64 left/right shifts | shift_lanes, intrinsic uint32 count conversion and overshift zero |
| u32_eq | equal_u32 returning full lane masks |
| random/randomize | random_word with explicit lane-order profile and caller draw ownership |
| stream output | format_word, original low-bit-first diagnostic order |

The complete existing source probe template instantiates for b256_avx under
`-arch x86_64 -mavx2`;this compiles every exercised method, including random
construction and mutation. The original weaker AVX guard defect remains recorded
in PHYSICAL_PACKED_WORD_AUDIT.md. ARM/portable256 and translated-SSE numerical
observations, shared native width256 tests and existing physical consumers are
current. Direct AVX runtime seeded sequences and throughput remain unmeasured.
Source random argument evaluation is compiler-dependent;the explicit lane-order
profile is not a cross-compiler RNG-equivalence claim.

K-0275 is accepted for complete functional migration. Pointer layout, alignas
and intrinsic storage are represented by the native owner rather than copied
into IR. Original guard errors and the missing AVX platform certificate remain
separate. Helpers emit zero circuit primitives,measurements or private work and
have no independent QEC model.

## K-0277: complete b512_avx.h

The same complete responsibility map applies at width512 and eight uint64
lanes. The source additionally implements u32_eq by expanding a comparison
mask to full lane masks;equal_u32 supplies exactly that numerical operation.
All other declarations, compound updates, constructors and diagnostics have
been inspected, including the eight-draw random construction.

The complete source probe template instantiates for b512_avx with
`-arch x86_64 -mavx2 -mavx512f -mavx512dq`. This is compilation, not execution.
The source AVX512F-only guard omits the DQ requirement and is not repaired.
Native width512 functional tests and original portable512 execution are current;
direct AVX512 execution, seeded trajectories and hardware timing remain missing
certificates. K-0277 is accepted for complete functional responsibilities under
the approved rule, retaining those explicit limits. No optimized backend or
performance equivalence is introduced.

## K-0280: complete simd.h alias selection

All seven includes and four aliases were reviewed. The existing native width
argument selects64/128/256/512 numerical storage while preserving FlagQuantum's
representation and canonical seeded entry. Original C++ aliases are not exported
as another public value hierarchy. Compile-time feature selection is recorded
independently of runtime numerical behavior:

| Original compile profile | b64 / b128 / b256 / b512 |
| --- | --- |
| x86 SSE | polyfill64 / SSE128 / polyfill256 / polyfill512 |
| x86 AVX2 | polyfill64 / SSE128 / AVX256 / polyfill512 |
| x86 AVX512F+DQ with AVX2 | polyfill64 / SSE128 / AVX256 / AVX512 |

Fresh static_assert probes verify all aliases against the unchanged header.
The native ARM and translated-SSE fixtures independently execute their original
alias outputs. This header defines no numerical algorithm, gate or backend
policy beyond those selected owners. K-0280 is accepted with AVX runtime
certificates still absent and weak source feature guards retained.

## K-0281: complete simd.perf.h

All four benchmark-generation macros were inspected:three optional ISA groups
and the combined macro. Fresh preprocessor/compile probes preserve every emitted
variant name and the exact order:AVX512 when enabled,AVX when enabled,SSE when
enabled,then512/256/128/64polyfills. There are5/6/7variant bodies in the three
x86 profiles above;each selects the original W type in its own scope.

Native benchmarks and existing consumers use the same explicit width owner.
This header contains no workload or measurement itself,so registering its full
variant family does not certify any speed target. Source weak ISA guards and
unexecuted AVX/AVX512 workloads stay disclosed. K-0281 is accepted for its
complete benchmark-generation responsibility,with zero quantum resource cost.

## K-0283: complete simd.test.h

All four test-generation macros were inspected. The same fresh three-profile
probe verifies original test variant names, W bindings and exact order. Test
and benchmark family lists are compared directly and agree for each profile.
No variant is silently removed to obtain acceptance. Native test parameterization
uses explicit width/lane profiles rather than importing foreign macro names.

K-0283 is accepted for complete test-family selection. Compiled AVX variants
remain unexecuted on this host;their runtime certificates are separate from
macro expansion. No source test body, assertion or feature guard is rewritten.
