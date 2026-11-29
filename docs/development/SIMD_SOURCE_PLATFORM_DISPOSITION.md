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
