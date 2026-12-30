"""Stream Pauli coefficient tiles and exchange nonlocal rotation branches."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import cupy as cp

_SOURCE = r"""
extern "C" __global__ void pauli_tiles(
    unsigned long long initial, unsigned first, unsigned size,
    const int* shifts, const unsigned char* delta, const double* factors,
    const double* branches, const unsigned long long* changes,
    const unsigned* split, const unsigned* peer, int gates, double* out
#ifdef STAGED
    , int begin, int stop, unsigned previous, unsigned long long* keys,
    double* weights, const double* incoming, double* outgoing
#endif
) {
    const unsigned t = threadIdx.x;
    const unsigned i = blockIdx.x * 256 + t;
    const unsigned slot = first + i;
    unsigned long long key = initial;
    double w = i < size ? 1.0 : 0.0;
    __shared__ double other[256];
#ifdef STAGED
    if (begin && i < size) {
        key = keys[i];
        w = weights[i] + incoming[i ^ previous];
    }
#else
    const int begin = 0, stop = gates;
#endif
    for (int g = begin; g < stop; ++g) {
        const int a = shifts[2*g], b = shifts[2*g+1];
        const int j = 16*g + ((key >> a)&3) + 4*((key >> b)&3);
#ifdef STAGED
        if (peer[g] >= 256 || peer[g] >= size) {
            // A nonlocal gate always terminates its segment. Each rank
            // retains its primary coefficient and sends the branch only.
            if (i < size) {
                keys[i] = key;
                weights[i] = w * factors[j];
                outgoing[i] = w * branches[j];
            }
            return;
        }
#endif
        if (peer[g]) {
            // Receive the contribution from the unique XOR partner. All
            // lanes participate, including zero coefficients and padding.
            const double sent = w * branches[j];
            if (peer[g] < 32) {
                w = w*factors[j] + __shfl_xor_sync(0xffffffff, sent, peer[g]);
            } else {
                other[t] = sent;
                __syncthreads();
                w = w*factors[j] + other[t ^ peer[g]];
                __syncthreads();
            }
        } else if (slot & split[g]) {
            key ^= changes[g];
            w *= branches[j];
        } else {
            w *= factors[j];
            const unsigned long long d = delta[j];
            key ^= (d & 3) << a;
            key ^= (d >> 2) << b;
        }
    }
    __shared__ unsigned count[256];
    count[t] = w != 0;
    other[t] = key & 0x5555555555555555ULL ? 0 : w;
    for (int gap = 128; gap; gap /= 2) {
        __syncthreads();
        if (t < gap) {
            other[t] += other[t+gap];
            count[t] += count[t+gap];
        }
    }
    if (!t) {
        out[2*blockIdx.x] = other[0];
        out[2*blockIdx.x+1] = count[0];
    }
}
"""


def tile_kernel() -> cp.RawKernel:
    """Keep the same multiply and addition boundaries as sparse readout."""
    import cupy as cp

    return cp.RawKernel(_SOURCE, "pauli_tiles", options=("--fmad=false",))


def staged_kernel() -> cp.RawKernel:
    """Compile the segmented variant only for nonlocal plans."""
    import cupy as cp

    return cp.RawKernel(_SOURCE, "pauli_tiles", options=("--fmad=false", "-DSTAGED=1"))


def _exchange(
    devices: tuple[int, ...],
    streams: list[Any],
    buffers: list[Any],
    partner: int,
    source: int,
    events: list[Any],
) -> None:
    """Copy the outgoing vectors and fence their reuse on both endpoints."""
    import cupy as cp

    # Every source has one consumer since XOR is a permutation. Record
    # every producer before submitting any cross-device wait.
    for rank, d in enumerate(devices):
        with cp.cuda.Device(d):
            events[rank].record(streams[rank])
    for rank, d in enumerate(devices):
        other = rank ^ partner
        with cp.cuda.Device(d):
            stream = streams[rank]
            stream.wait_event(events[other])
            src = buffers[other][source]
            dst = buffers[rank][1 - source]
            dst.data.copy_from_device_async(src.data, src.nbytes, stream)
    # A wait binds the latest record at submission. Re-record after all
    # the producer waits above, then protect sources from early overwrite.
    for rank, d in enumerate(devices):
        with cp.cuda.Device(d):
            events[rank].record(streams[rank])
    for rank, d in enumerate(devices):
        with cp.cuda.Device(d):
            streams[rank].wait_event(events[rank ^ partner])


def run_segments(
    devices: tuple[int, ...],
    compiled: list[tuple[Any, tuple[Any, ...]]],
    initial: int,
    local: int,
    gates: int,
    cuts: tuple[tuple[int, int], ...],
) -> list[Any]:
    """Queue one segment per device and transfer only off-rank contributions."""
    import cupy as cp

    blocks = (local + 255) // 256
    streams, events, buffers, arguments, totals = [], [], [], [], []
    for rank, d in enumerate(devices):
        with cp.cuda.Device(d):
            streams.append(cp.cuda.get_current_stream())
            events.append(cp.cuda.Event(disable_timing=True))
            buffers.append(
                (cp.empty(local, dtype=cp.float64), cp.empty(local, dtype=cp.float64))
            )
            keys = cp.empty(local, dtype=cp.uint64)
            weights = cp.empty(local, dtype=cp.float64)
            partial = cp.empty((blocks, 2), dtype=cp.float64)
            prefix = (
                cp.uint64(initial),
                cp.uint32(rank * local),
                cp.uint32(local),
                *compiled[rank][1],
                cp.int32(gates),
                partial,
            )
            arguments.append((prefix, keys, weights, partial))

    begin = previous = source = 0
    # Batch local segments by device until the next peer transfer. A final
    # reduction also consumes a branch when the last gate crosses a boundary.
    batch = []
    for stop, mask in (*cuts, (gates, 0)):
        batch.append((cp.int32(begin), cp.int32(stop), cp.uint32(previous), source))
        begin = stop
        previous = mask & (local - 1)
        partner = mask // local
        if mask and not partner:
            source = 1 - source
            # For large slices, interleave launches so the last device
            # starts work before the first has queued its entire segment.
            if local < (1 << 23) or len(batch) < 4:
                continue
        for rank, d in enumerate(devices):
            with cp.cuda.Device(d):
                kernel = compiled[rank][0]
                prefix, keys, weights, partial = arguments[rank]
                for start, end, offset, bank in batch:
                    kernel(
                        (blocks,),
                        (256,),
                        (
                            *prefix,
                            start,
                            end,
                            offset,
                            keys,
                            weights,
                            buffers[rank][1 - bank],
                            buffers[rank][bank],
                        ),
                    )
                if not mask:
                    totals.append(partial.sum(axis=0))
        batch.clear()
        if partner:
            _exchange(devices, streams, buffers, partner, source, events)
    return totals


_COMPACT = r"""
extern "C" __global__ void compact_tiles(
    unsigned long long initial, unsigned first, unsigned size,
    const int* shifts, const unsigned char* delta, const double* factors,
    const double* branches, const unsigned long long* changes,
    const unsigned* split, const unsigned* peer,
    const unsigned long long* lookup, int begin, int stop, int shift,
    int final, double* data, const double* remote, double* dest, double* out
) {
    // Gather five successive partner bits into a block, retaining eight
    // contiguous doubles per transaction. Each block owns a disjoint tile.
    const unsigned t = threadIdx.x;
    const unsigned low = (1u << shift) - 1;
    const unsigned x = blockIdx.x * 8 + (t & 7);
    const unsigned i = (x & low) | ((t >> 3) << shift) | ((x & ~low) << 5);
    const unsigned slot = first + i;
    unsigned long long key = initial;
    double w = 1;
    __shared__ double sent[256];
    if (begin) {
        w = data[i];
        if (peer[begin] >= size) {
            // Commuting partners have zero sine on both endpoints.
            // Suppress these peer loads without dropping any small terms.
            for (int k=0; k<4; ++k)
                key ^= lookup[256*k + ((slot >> (8*k)) & 255)];
            const int a = shifts[2*begin], b = shifts[2*begin+1];
            const int j = 16*begin + ((key >> a)&3) + 4*((key >> b)&3);
            // Multiplying by the generator reverses the sine sign.
            if (branches[j] != 0)
                w = w*factors[j] - remote[i]*branches[j];
            ++begin;
        } else {
            if (!__syncthreads_or(w != 0)) {
                if (final) {
                    if (!t) out[2*blockIdx.x] = out[2*blockIdx.x+1] = 0;
                }
                return;
            }
            for (int k=0; k<4; ++k)
                key ^= lookup[256*k + ((slot >> (8*k)) & 255)];
        }
    }
    for (int g=begin; g<stop; ++g) {
        const int a=shifts[2*g], b=shifts[2*g+1];
        const int j=16*g + ((key >> a)&3) + 4*((key >> b)&3);
        if (peer[g]) {
            if (!begin && (!g || !peer[g-1]) && !__syncthreads_or(w != 0)) {
                dest[i] = 0;
                return;
            }
            const unsigned mask = (peer[g] & 7) | ((peer[g] >> shift) << 3);
            const double v = w * branches[j];
            if (mask < 32) {
                w = w*factors[j] + __shfl_xor_sync(0xffffffff, v, mask);
            } else {
                sent[t] = v;
                __syncthreads();
                w = w*factors[j] + sent[t ^ mask];
                __syncthreads();
            }
        } else if (slot & split[g]) {
            key ^= changes[g];
            w *= branches[j];
        } else {
            w *= factors[j];
            const unsigned long long d = delta[j];
            key ^= (d & 3) << a;
            key ^= (d >> 2) << b;
        }
    }
    if (!final) {
        dest[i] = w;
        return;
    }
    __shared__ unsigned count[256];
    count[t] = w != 0;
    sent[t] = key & 0x5555555555555555ULL ? 0 : w;
    for (int gap=128; gap; gap/=2) {
        __syncthreads();
        if (t < gap) {
            sent[t] += sent[t+gap];
            count[t] += count[t+gap];
        }
    }
    if (!t) {
        out[2*blockIdx.x] = sent[0];
        out[2*blockIdx.x+1] = count[0];
    }
}
"""


def compact_kernel() -> cp.RawKernel:
    import cupy as cp

    return cp.RawKernel(_COMPACT, "compact_tiles", options=("--fmad=false",))


def run_compact(
    devices: tuple[int, ...],
    compiled: list[tuple[Any, tuple[Any, ...]]],
    initial: int,
    local: int,
    stages: tuple[tuple[int, int, int, int], ...],
) -> list[Any]:
    """Read immutable peer inputs directly, alternating banks at rank cuts."""
    import cupy as cp

    blocks = local // 256
    banks = 2 if any(stage[3] for stage in stages) else 1
    buffers, streams, events, partials, totals = [], [], [], [], []
    for d in devices:
        with cp.cuda.Device(d):
            streams.append(cp.cuda.get_current_stream())
            events.append(cp.cuda.Event(disable_timing=True))
            buffers.append([cp.empty(local, dtype=cp.float64) for _ in range(banks)])
            partials.append(cp.empty((blocks, 2), dtype=cp.float64))

    bank = 0
    for begin, stop, shift, partner in stages:
        target = bank ^ int(bool(partner))
        if partner:
            for r, d in enumerate(devices):
                with cp.cuda.Device(d):
                    events[r].record(streams[r])
        for r, d in enumerate(devices):
            with cp.cuda.Device(d):
                if partner:
                    streams[r].wait_event(events[r ^ partner])
                kernel, args = compiled[r]
                final = stop == stages[-1][1]
                kernel(
                    (blocks,),
                    (256,),
                    (
                        cp.uint64(initial),
                        cp.uint32(r * local),
                        cp.uint32(local),
                        *args,
                        cp.int32(begin),
                        cp.int32(stop),
                        cp.int32(shift),
                        cp.int32(final),
                        buffers[r][bank],
                        cp.uint64(buffers[r ^ partner][bank].data.ptr),
                        buffers[r][target],
                        partials[r],
                    ),
                )
                if final:
                    totals.append(partials[r].sum(axis=0))
        if partner:
            # Both endpoints must finish reading before either reuses its bank.
            for r, d in enumerate(devices):
                with cp.cuda.Device(d):
                    events[r].record(streams[r])
            for r, d in enumerate(devices):
                with cp.cuda.Device(d):
                    streams[r].wait_event(events[r ^ partner])
        bank = target
    return totals
