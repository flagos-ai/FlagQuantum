// Exact OSD-0 in detector space. A row stores its linear combination of
// original equations (D bits), not its projection onto all M mechanisms.
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdint>

namespace {
constexpr unsigned full = 0xffffffff;
constexpr int threads = 256;

// Cache one aligned panel per row. Once published, the pivot and all
// consumers at its rank necessarily refer to the same panel.
constexpr int panel = 256;
constexpr int short_panel = 32;  // One word per lane for register-resident rows.
constexpr bool short_row(int d) { return d > 1024 && d <= 4096; }

__global__ void pack(unsigned *tiles, const int64_t *rank, const int64_t *vars,
                     const int64_t *checks, int edges, int d, int m, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= edges) return;
    int k = rank[size_t(blockIdx.y) * m + vars[i]];
    if (k < stride * 32)
        atomicXor(tiles + (size_t(blockIdx.y) * d + checks[i]) * stride + k / 32, 1u << (k % 32));
}

// Four 16-bit detector indices per ranked column in the common low-degree
// case. Missing indices point to a dedicated zero bit in shared memory.
using Packed = unsigned long long;
template<class Descriptor>
__global__ void reorder(Descriptor *packed, const int64_t *order, const int *columns,
                        const int *starts, int d, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    size_t pos = size_t(blockIdx.y) * m + i;
    int k = order[pos];
    int a = starts[k], end = starts[k + 1];
    uint4 ids = make_uint4(a < end ? columns[a] : d, a + 1 < end ? columns[a+1] : d,
                           a + 2 < end ? columns[a+2] : d, a + 3 < end ? columns[a+3] : d);
    if constexpr (sizeof(Descriptor) == 16) {
        packed[pos] = ids;
    } else {
        packed[pos] = Packed(ids.x) | (Packed(ids.y) << 16) |
                      (Packed(ids.z) << 32) | (Packed(ids.w) << 48);
    }
}

__device__ __forceinline__ unsigned packed_parity(Packed x, const unsigned *v) {
    unsigned parity = 0;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        unsigned index = (x >> (16 * a)) & 65535u;
        parity ^= v[index / 32] >> (index % 32);
    }
    return parity & 1;
}

template<bool fast, class Descriptor = Packed, int groups = 0>
__device__ __forceinline__ void eliminate_rows(
    unsigned *matrix, int *owners, int *leads, unsigned *tiles, const int64_t *order,
    const Descriptor *packed, const int *columns, const int *starts, int d, int m, int w, int stride) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= d) return;
    int lane = threadIdx.x % 32;
    matrix += size_t(blockIdx.y) * d * w;
    tiles += size_t(blockIdx.y) * d * stride;
    owners += size_t(blockIdx.y) * m;
    order += size_t(blockIdx.y) * m;
    if (fast) packed += size_t(blockIdx.y) * m;
    unsigned *dst = matrix + size_t(row) * w;
    unsigned *tile = tiles + size_t(row) * stride;
    extern __shared__ unsigned scratch[];
    unsigned *v = scratch + (threadIdx.x / 32) * (w + 1);
    if (!lane) v[w] = 0;
    // Keep short detector combinations in registers, scattering to shared
    // memory only when a later panel needs random access to detector bits.
    static_assert(!groups || (fast && sizeof(Descriptor) == sizeof(Packed)));
    unsigned combination[groups ? groups : 1];
    if constexpr (groups) {
        #pragma unroll
        for (int a = 0; a < groups; ++a)
            combination[a] = (32 * a + lane == row / 32) ? 1u << (row % 32) : 0;
    } else {
        for (int i = lane; i < w; i += 32) v[i] = (i == row / 32) ? 1u << (row % 32) : 0;
    }
    constexpr int slots = (groups ? short_panel : panel) / 32;
    static_assert(panel % 32 == 0 && short_panel % 32 == 0);
    unsigned words[slots];
    int base = 0;
    for (int start = 0; start < m; start += stride * 32) {
        __syncwarp();
        if (start) {
            if constexpr (groups) {
                #pragma unroll
                for (int a = 0; a < groups; ++a)
                    if (32 * a + lane < w) v[32 * a + lane] = combination[a];
                __syncwarp();
                // A ballot forms one word. Keep it in the owning lane
                // instead of writing and reloading an unpublished panel.
                #pragma unroll
                for (int a = 0; a < slots; ++a) {
                    unsigned result = 0;
                    #pragma unroll 8
                    for (int u = 0; u < 32; ++u) {
                        int k = start + (a * 32 + u) * 32 + lane;
                        unsigned parity = k < m ? packed_parity(packed[k], v) : 0;
                        unsigned bits = __ballot_sync(full, parity);
                        if (lane == u) result = bits;
                    }
                    words[a] = result;
                }
            } else {
                for (int j = 0; j < stride && start + j * 32 < m; j += 8) {
                    unsigned result = 0;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        int k = start + (j + u) * 32 + lane;
                        unsigned parity = 0;
                        if (k < m) {
                            if constexpr (sizeof(Descriptor) == 16) {
                                uint4 x = packed[k];
                                parity = (v[x.x / 32] >> (x.x % 32)) ^ (v[x.y / 32] >> (x.y % 32))
                                       ^ (v[x.z / 32] >> (x.z % 32)) ^ (v[x.w / 32] >> (x.w % 32));
                            } else if (fast) {
                                parity = packed_parity(packed[k], v);
                            } else {
                                int col = order[k];
                                for (int a = starts[col]; a < starts[col + 1]; ++a) {
                                    int x = columns[a];
                                    parity ^= v[x / 32] >> (x % 32);
                                }
                            }
                        }
                        unsigned bits = __ballot_sync(full, parity & 1);
                        if (lane == u) result = bits;
                    }
                    if (lane < 8) tile[j + lane] = result;
                }
            }
            __syncwarp();
        }
        if constexpr (fast && sizeof(Descriptor) == sizeof(Packed)) {
            // Only candidate pivots publish their panel. The last panel
            // can be incomplete.
            if (!groups || !start) {
                #pragma unroll
                for (int a = 0; a < slots; ++a) {
                    int j = a * 32 + lane;
                    words[a] = start + j * 32 < m ? tile[j] : 0;
                }
            }
            while (true) {
                // Find the earliest word locally before reducing bit offsets.
                // An empty lane has group == slots and __clz(0) == 32,
                // so its offset is beyond the panel even in lane zero.
                unsigned word = 0;
                int group = slots;
                #pragma unroll
                for (int a = slots - 1; a >= 0; --a) {
                    if (words[a]) {
                        word = words[a];
                        group = a;
                    }
                }
                int first = (group * 32 + lane) * 32 + __clz(__brev(word));
                int bit = __reduce_min_sync(full, first);
                if (bit >= slots * 1024) break;
                int col = start + bit;
                cuda::atomic_ref<int, cuda::thread_scope_device> slot(owners[col]);
                int owner = -1;
                // Look ahead to a set bit in another lane. Only the leading
                // column may claim a pivot. The second must already be owned.
                int second = slots * 1024;
                int other = -1;
                if constexpr (groups) {
                    second = __reduce_min_sync(full, first == bit ? slots * 1024 : first);
                    if (lane < 2 && (!lane || second < slots * 1024)) {
                        int k = start + (lane ? second : bit);
                        cuda::atomic_ref<int, cuda::thread_scope_device> pick(owners[k]);
                        owner = pick.load(cuda::memory_order_acquire);
                    }
                    other = __shfl_sync(full, owner, 1);
                } else if (!lane) {
                    owner = slot.load(cuda::memory_order_acquire);
                }
                owner = __shfl_sync(full, owner, 0);
                if (owner == -1) {
                    if constexpr (groups) {
                        #pragma unroll
                        for (int a = 0; a < groups; ++a)
                            if (32 * a + lane < w) dst[32 * a + lane] = combination[a];
                    } else {
                        for (int i = lane; i < w; i += 32) dst[i] = v[i];
                    }
                    #pragma unroll
                    for (int a = 0; a < slots; ++a) tile[a * 32 + lane] = words[a];
                    __syncwarp();
                    if (!lane) slot.compare_exchange_strong(owner, row, cuda::memory_order_acq_rel);
                    owner = __shfl_sync(full, owner, 0);
                }
                __syncwarp();
                if (owner == -1) {
                    if (!lane) leads[size_t(blockIdx.y) * d + row] = col;
                    return;
                }
                const unsigned *src = tiles + size_t(owner) * stride;
                if constexpr (groups) {
                    const unsigned *pivot = matrix + size_t(owner) * w;
                    if (other >= 0) {
                        const unsigned *extra = tiles + size_t(other) * stride;
                        const unsigned *more = matrix + size_t(other) * w;
                        // If the first XOR already clears the second bit,
                        // suppress its row. A later pivot cannot alter any
                        // earlier column, even if an intervening bit appears.
                        unsigned mask = ((src[second / 32] >> (second % 32)) & 1) - 1u;
                        #pragma unroll
                        for (int a = 0; a < slots; ++a) {
                            int i = a * 32 + lane;
                            words[a] ^= src[i] ^ (extra[i] & mask);
                        }
                        #pragma unroll
                        for (int a = 0; a < groups; ++a) {
                            int i = a * 32 + lane;
                            if (i < w) combination[a] ^= pivot[i] ^ (more[i] & mask);
                        }
                        continue;
                    }
                }
                #pragma unroll
                for (int a = 0; a < slots; ++a) words[a] ^= src[a * 32 + lane];
                if constexpr (groups) {
                    const unsigned *pivot = matrix + size_t(owner) * w;
                    #pragma unroll
                    for (int a = 0; a < groups; ++a)
                        if (32 * a + lane < w) combination[a] ^= pivot[32 * a + lane];
                } else {
                    for (int i = lane; i < w; i += 32) v[i] ^= matrix[size_t(owner) * w + i];
                }
            }
            continue;
        }
        base = 0;
        while (base < stride && start + base * 32 < m) {
            int j = base + lane;
            unsigned word = j < stride && start + j * 32 < m ? tile[j] : 0;
            unsigned active = __ballot_sync(full, word != 0);
            if (!active) {
                base += 32;
                continue;
            }
            int first = __ffs(active) - 1;
            base += first;
            int col = start + base * 32 + __shfl_sync(full, __ffs(word), first) - 1;
            // A published pivot is immutable. Avoid copying an entire
            // detector row and contending on a CAS for an occupied column.
            cuda::atomic_ref<int, cuda::thread_scope_device> slot(owners[col]);
            int owner = -1;
            if (!lane) owner = slot.load(cuda::memory_order_acquire);
            owner = __shfl_sync(full, owner, 0);
            if (owner == -1) {
                for (int i = lane; i < w; i += 32) dst[i] = v[i];
                __syncwarp();
                if (!lane) slot.compare_exchange_strong(owner, row, cuda::memory_order_acq_rel);
                owner = __shfl_sync(full, owner, 0);
            }
            // Propagate lane zero's acquire to all pivot consumers.
            __syncwarp();
            if (owner == -1) {
                if (!lane) leads[size_t(blockIdx.y) * d + row] = col;
                return;
            }
            for (int i = lane; i < w; i += 32) v[i] ^= matrix[size_t(owner) * w + i];
            for (int i = base + lane; i < stride; i += 32) tile[i] ^= tiles[size_t(owner) * stride + i];
            __syncwarp();
        }
    }
}

template<bool fast, class Descriptor = Packed>
__global__ void eliminate(unsigned *matrix, int *owners, int *leads,
                          unsigned *tiles, const int64_t *order, const Descriptor *packed,
                          const int *columns, const int *starts, int d, int m, int w, int stride) {
    eliminate_rows<fast, Descriptor>(matrix, owners, leads, tiles, order, packed,
                                     columns, starts, d, m, w, stride);
}

// Limit register pressure only on the measured short-panel path. The
// eight-word panel needs more registers and spills under the same cap.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800 && __CUDACC_VER_MAJOR__ >= 13
__maxnreg__(32)
#endif
__global__ void eliminate_short(unsigned *matrix, int *owners, int *leads,
                                unsigned *tiles, const int64_t *order, const Packed *packed,
                                int d, int m, int w, int stride) {
    eliminate_rows<true, Packed, 4>(matrix, owners, leads, tiles, order, packed,
                                    nullptr, nullptr, d, m, w, stride);
}

// In descending pivot order, the parity of the current residual against
// this combination is exactly the pivot variable. Flip its sparse column.
__global__ void solve(const unsigned *matrix, const int *owners, const int *pivots,
                      const int64_t *order, const int *columns, const int *starts,
                      const bool *rhs, bool *hard, int d, int m, int w) {
    int t = threadIdx.x;
    matrix += size_t(blockIdx.x) * d * w;
    owners += size_t(blockIdx.x) * m;
    pivots += size_t(blockIdx.x) * d;
    order += size_t(blockIdx.x) * m;
    hard += size_t(blockIdx.x) * m;
    rhs += size_t(blockIdx.x) * d;
    extern __shared__ unsigned residual[];
    __shared__ unsigned partial[threads / 32];
    for (int i = t; i < w * 32; i += threads) {
        unsigned word = __ballot_sync(full, i < d && rhs[i]);
        if (!(t % 32)) residual[i / 32] = word;
    }
    __syncthreads();
    for (int i = 0; i < d; ++i) {
        int col = pivots[i];
        if (col < 0) break;
        int variable = order[col];
        int start = starts[variable], end = starts[variable + 1];
        const unsigned *row = matrix + size_t(owners[col]) * w;
        unsigned v = 0;
        for (int j = t; j < w; j += threads) v ^= row[j] & residual[j];
        v = __reduce_xor_sync(full, v);
        if (!(t % 32)) partial[t / 32] = v;
        __syncthreads();
        if (t < 32) {
            unsigned x = t < threads / 32 ? partial[t] : 0;
            x = __reduce_xor_sync(full, x);
            if (__popc(x) & 1) {
                if (!t) hard[variable] ^= true;
                for (int j = start + t; j < end; j += 32) {
                    int k = columns[j];
                    atomicXor(residual + k / 32, 1u << (k % 32));
                }
            }
        }
        __syncthreads();
    }
}
// Sparse entries are unique (word index, nonzero bits) pairs. A negative
// count encodes the complement of a dense slot number.
constexpr int sparse_words = 16;
struct SparseRow {
    int count;
    unsigned index[sparse_words], value[sparse_words];
};

template<class Rank>
__global__ void nominate(const int64_t *offsets, const int64_t *vars,
                         const Rank *rank, int *owners, int *leads,
                         SparseRow *rows, int d, int m) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= d) return;
    int k = m;
    for (int j = offsets[row] + lane; j < offsets[row + 1]; j += 32)
        k = min(k, int(rank[size_t(blockIdx.y) * m + vars[j]]));
    k = __reduce_min_sync(full, k);
    if (!lane && k < m) {
        size_t i = size_t(blockIdx.y) * d + row;
        rows[i].index[0] = row / 32;
        rows[i].value[0] = 1u << (row % 32);
        rows[i].count = 1;
        leads[i] = k;
        atomicMax(owners + size_t(blockIdx.y) * m + k, row);
    }
}

// Keep only contested equations in the expensive projection kernel.
// Kernel boundaries publish the initial pivots without inter-block waits.
__global__ void compact(int *owners, int *leads, int *queue, int *counts, int d, int m) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= d) return;
    size_t i = size_t(blockIdx.y) * d + row;
    int k = leads[i];
    if (k >= 0 && owners[size_t(blockIdx.y) * m + k] != row) {
        int pos = atomicAdd(counts + blockIdx.y, 1);
        queue[size_t(blockIdx.y) * d + pos] = row;
    }
}

__device__ int next_pivot(const uint4 *cols, const unsigned *v, int start, int m) {
    int lane = threadIdx.x;
    for (int i = start; i < m; i += 128) {
        int best = m;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = i + j * 32 + lane;
            if (k < m) {
                uint4 x = cols[k];
                unsigned bit = (v[x.x / 32] >> (x.x % 32)) ^ (v[x.y / 32] >> (x.y % 32))
                             ^ (v[x.z / 32] >> (x.z % 32)) ^ (v[x.w / 32] >> (x.w % 32));
                if (bit & 1) best = min(best, k);
            }
        }
        int k = __reduce_min_sync(full, best);
        if (k < m) return k;
    }
    return m;
}

__device__ int encode(SparseRow *out, const unsigned *v, int w) {
    int n = 0, lane = threadIdx.x;
    for (int base = 0; base < w; base += 32) {
        int i = base + lane;
        unsigned bits = i < w ? v[i] : 0;
        unsigned mask = __ballot_sync(full, bits != 0);
        if (n + __popc(mask) > sparse_words) return -1;
        if (bits) {
            int k = n + __popc(mask & ((1u << lane) - 1));
            out->index[k] = i;
            out->value[k] = bits;
        }
        n += __popc(mask);
    }
    return n;
}

// One page covers 1024 consecutive detectors. Store only touched pages,
// in ascending order, so dependencies need at most a binary search.
constexpr int page_words = 33;
__device__ int store_pages(unsigned *pool, int *used, int capacity, SparseRow *out,
                           const unsigned *v, int w) {
    int lane = threadIdx.x, pages = 0;
    for (int base = 0; base < w; base += 32)
        pages += __any_sync(full, base + lane < w && v[base + lane]);
    int first = 0;
    if (!lane) first = atomicAdd(used, pages);
    first = __shfl_sync(full, first, 0);
    if (first > capacity - pages) return -1;
    if (!lane) out->index[0] = pages;
    unsigned *page = pool + size_t(first) * page_words;
    for (int base = 0; base < w; base += 32) {
        unsigned word = base + lane < w ? v[base + lane] : 0;
        if (__any_sync(full, word != 0)) {
            if (!lane) page[0] = base;
            page[1 + lane] = word;
            page += page_words;
        }
    }
    return first;
}

__device__ unsigned page_word(const unsigned *pages, int count, unsigned word) {
    int low = 0, high = count;
    while (low < high) {
        int mid = (low + high) / 2;
        const unsigned *page = pages + mid * page_words;
        if (word < page[0]) high = mid;
        else if (word - page[0] >= 32) low = mid + 1;
        else return page[1 + word - page[0]];
    }
    return 0;
}

// After the first collision the row is exactly the XOR of two unit rows.
// Search only their incident mechanisms and reject common columns by parity.
template<class Rank>
__device__ int pair_pivot(int a, int b, const int64_t *offsets, const int64_t *vars,
                          const Rank *rank, const uint4 *cols, int start, int m) {
    int best = m;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int row = j ? b : a;
        for (int i = offsets[row] + threadIdx.x; i < offsets[row + 1]; i += 32) {
            int k = rank[vars[i]];
            if (k < start || k >= best) continue;
            uint4 c = cols[k];
            unsigned other = j ? a : b;
            if (c.x != other && c.y != other && c.z != other && c.w != other)
                best = k;
        }
    }
    return __reduce_min_sync(full, best);
}

// Retry uses the same slab for one whole shot. No CPU branch or dynamic
// allocation is needed when a CUDA graph encounters unexpected fill-in.
template<bool retry, bool paged = false, class Rank = int64_t>
__global__ void hybrid(unsigned *pool, SparseRow *rows, int *owners, int *leads,
                       const uint4 *cols, const int *queue, const int *counts,
                       int *used, int d, int m, int w, int capacity,
                       const int64_t *offsets = nullptr, const int64_t *vars = nullptr,
                       const Rank *rank = nullptr) {
    int shot = blockIdx.y;
    int lane = threadIdx.x;
    if constexpr (retry) {
        if (*used <= capacity) return;
    } else {
        if (blockIdx.x >= counts[shot]) return;
        pool += size_t(shot) * capacity * (paged ? page_words : w);
        rows += size_t(shot) * d;
        used += shot;
    }
    owners += size_t(shot) * m;
    leads += size_t(shot) * d;
    cols += size_t(shot) * m;
    int row = retry ? int(blockIdx.x) : queue[size_t(shot) * d + blockIdx.x];
    extern __shared__ unsigned v[];
    for (int i = lane; i <= w; i += 32)
        v[i] = i == row / 32 ? 1u << (row % 32) : 0;
    __syncwarp();
    int k = retry ? next_pivot(cols, v, 0, m) : leads[row];
    if (!lane) leads[row] = -1;
    bool initial = true;
    int slot = -1;
    while (k < m) {
        cuda::atomic_ref<int, cuda::thread_scope_device> pivot(owners[k]);
        int owner = -1;
        if (!lane) owner = pivot.load(cuda::memory_order_acquire);
        owner = __shfl_sync(full, owner, 0);
        if (owner == -1) {
            int n = -1;
            if constexpr (!retry) n = encode(rows + row, v, w);
            if (n < 0) {
                if constexpr (paged) {
                    slot = store_pages(pool, used, capacity, rows + row, v, w);
                    if (slot < 0) return;
                } else {
                    if constexpr (retry) slot = row;
                    if (slot < 0) {
                        if (!lane) slot = atomicAdd(used, 1);
                        slot = __shfl_sync(full, slot, 0);
                        if (slot >= capacity) return;
                    }
                    for (int i = lane; i < w; i += 32) pool[size_t(slot) * w + i] = v[i];
                }
                n = ~slot;
            }
            if (!retry && !lane) rows[row].count = n;
            __syncwarp();
            if (!lane) pivot.compare_exchange_strong(owner, row, cuda::memory_order_acq_rel);
            owner = __shfl_sync(full, owner, 0);
            if (owner == -1) {
                if (!lane) leads[row] = k;
                return;
            }
        }
        __syncwarp();
        int n = retry ? ~owner : rows[owner].count;
        if (n < 0) {
            if constexpr (paged) {
                const unsigned *page = pool + size_t(~n) * page_words;
                for (int i = 0; i < rows[owner].index[0]; ++i, page += page_words) {
                    unsigned word = page[0] + lane;
                    if (word < w) v[word] ^= page[1 + lane];
                }
            } else {
                for (int i = lane; i < w; i += 32) v[i] ^= pool[size_t(~n) * w + i];
            }
        } else if (lane < n) {
            v[rows[owner].index[lane]] ^= rows[owner].value[lane];
        }
        __syncwarp();
        if (paged && initial) {
            k = pair_pivot(row, owner, offsets, vars, rank + size_t(shot) * m, cols, k + 1, m);
            initial = false;
        } else {
            k = next_pivot(cols, v, k + 1, m);
        }
    }
}

__global__ void clear_retry(int *owners, int *leads, int d, int m,
                            const int *used, int capacity) {
    if (*used <= capacity) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) owners[i] = -1;
    if (i < d) leads[i] = -1;
}

// Solve a triangular panel in descending reliability-rank order. Each warp
// computes one RHS and one strict lower-triangular row against the same
// residual. Only the 16-bit substitution within a panel is sequential.
constexpr int tile_rows = 16;
template<bool paged = false>
__global__ void solve_panel(const unsigned *matrix, const int *owners, const int *pivots,
                            const int64_t *order, const int *columns, const int *starts,
                            const bool *rhs, bool *hard, int d, int m, int w,
                            const SparseRow *rows = nullptr, const int *used = nullptr,
                            int capacity = 0, const uint4 *packed = nullptr) {
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const size_t shot = blockIdx.x;
    if (used && ((used[shot] > capacity) == (rows != nullptr))) return;
    if (rows) rows += shot * d;
    matrix += shot * (rows ? capacity : d) * (paged ? page_words : w);
    if (paged) packed += shot * m;
    owners += shot * m;
    pivots += shot * d;
    order += shot * m;
    hard += shot * m;
    rhs += shot * d;
    extern __shared__ unsigned residual[];
    __shared__ int4 meta[tile_rows];
    __shared__ unsigned equations[tile_rows];
    __shared__ unsigned correction;
    for (int i = t; i < w * 32; i += tile_rows * 32) {
        unsigned word = __ballot_sync(full, i < d && rhs[i]);
        if (!lane) residual[i / 32] = word;
    }
    __syncthreads();
    for (int base = 0; base < d; base += tile_rows) {
        if (t < tile_rows) {
            int k = base + t < d ? pivots[base + t] : -1;
            if (k >= 0) {
                int col = order[k];
                meta[t] = make_int4(owners[k], col, starts[col], starts[col + 1]);
            } else {
                meta[t] = make_int4(-1, -1, 0, 0);
            }
        }
        __syncthreads();
        if (meta[0].x < 0) break;
        int4 current = meta[warp];
        unsigned sum = 0, dependency = 0;
        if (current.x >= 0) {
            int n = rows ? rows[current.x].count : ~current.x;
            const unsigned *row = n < 0 ? matrix + size_t(~n) * (paged ? page_words : w) : nullptr;
            // Coefficient for an earlier pivot is the parity of its sparse
            // detector column intersected with this equation's combination.
            if (lane < warp) {
                int4 prior = meta[lane];
                if (paged && n == 1 && __popc(rows[current.x].value[0]) == 1) {
                    unsigned detector = rows[current.x].index[0] * 32 + __ffs(rows[current.x].value[0]) - 1;
                    uint4 c = packed[pivots[base + lane]];
                    dependency = c.x == detector || c.y == detector || c.z == detector || c.w == detector;
                } else {
                    for (int j = prior.z; j < prior.w; ++j) {
                        int k = columns[j];
                        if (n < 0) {
                            unsigned word = paged ? page_word(row, rows[current.x].index[0], k / 32)
                                                  : row[k / 32];
                            dependency ^= word >> (k % 32);
                        } else {
                            for (int a = 0; a < n; ++a)
                                if (rows[current.x].index[a] == unsigned(k / 32))
                                    dependency ^= rows[current.x].value[a] >> (k % 32);
                        }
                    }
                }
            }
            if (paged && n < 0) {
                for (int i = 0; i < rows[current.x].index[0]; ++i, row += page_words) {
                    unsigned word = row[0] + lane;
                    if (word < w) sum ^= row[1 + lane] & residual[word];
                }
            } else if (n < 0) {
                #pragma unroll 8
                for (int j = lane; j < w; j += 32) sum ^= row[j] & residual[j];
            } else if (lane < n) {
                sum = rows[current.x].value[lane] & residual[rows[current.x].index[lane]];
            }
        }
        unsigned mask = __ballot_sync(full, dependency & 1);
        unsigned total = __reduce_xor_sync(full, sum);
        if (!lane) equations[warp] = mask | ((__popc(total) & 1u) << tile_rows);
        __syncthreads();
        if (!t) {
            unsigned bits = 1u << tile_rows;
            #pragma unroll
            for (int j = 0; j < tile_rows; ++j)
                bits |= (__popc(equations[j] & bits) & 1u) << j;
            correction = bits;
        }
        __syncthreads();
        if (current.x >= 0 && (correction & (1u << warp))) {
            if (!lane) hard[current.y] ^= true;
            for (int j = current.z + lane; j < current.w; j += 32) {
                int k = columns[j];
                atomicXor(residual + k / 32, 1u << (k % 32));
            }
        }
        __syncthreads();
    }
}
// The active panel is no longer needed after elimination. Reuse its
// allocation for the pivot metadata, including the intra-panel dependency
// mask. Unlike the residual, these masks are independent of earlier solves.
struct alignas(16) DenseStep {
    int owner;
    int variable;
    unsigned mask;
    unsigned reserved;
    Packed detectors;
};

__global__ void dense_steps(DenseStep *steps, const unsigned *matrix, const int *owners,
                            const int *pivots, const int64_t *order, const Packed *packed,
                            int d, int m, int w) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (i >= d) return;
    size_t shot = blockIdx.y;
    pivots += shot * d;
    int k = pivots[i];
    if (k < 0) {
        if (!lane) steps[shot * d + i] = {-1, -1, 0, 0, 0};
        return;
    }
    size_t pos = shot * m + k;
    int owner = owners[pos];
    const unsigned *row = matrix + (shot * d + owner) * w;
    unsigned bit = 0;
    int offset = i % tile_rows;
    if (lane < offset) {
        Packed c = packed[shot * m + pivots[i - offset + lane]];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned id = (c >> (16 * j)) & 65535u;
            if (id < unsigned(d)) bit ^= row[id / 32] >> (id % 32);
        }
    }
    unsigned mask = __ballot_sync(full, bit & 1);
    if (!lane) steps[shot * d + i] = {owner, int(order[pos]), mask, 0, packed[pos]};
}

__global__ void dense_apply(const DenseStep *steps, const unsigned *matrix,
                            const bool *rhs, bool *hard, int d, int m, int w) {
    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    size_t shot = blockIdx.x;
    steps += shot * d;
    matrix += shot * d * w;
    rhs += shot * d;
    hard += shot * m;
    extern __shared__ unsigned residual[];
    __shared__ unsigned equations[tile_rows], correction;
    for (int i = t; i < w * 32; i += blockDim.x) {
        unsigned word = __ballot_sync(full, i < d && rhs[i]);
        if (!lane) residual[i / 32] = word;
    }
    __syncthreads();
    // Prefetch a group of panels before consuming the dependent residual.
    constexpr int ahead = 4;
    for (int first = 0; first < d; first += tile_rows * ahead) {
        DenseStep data[ahead];
        unsigned values[ahead][4];
        #pragma unroll
        for (int a = 0; a < ahead; ++a) {
            int i = first + a * tile_rows + warp;
            data[a] = i < d ? steps[i] : DenseStep{-1, -1, 0, 0, 0};
        }
        #pragma unroll
        for (int a = 0; a < ahead; ++a) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int k = lane + j * 32;
                values[a][j] = data[a].owner >= 0 && k < w
                    ? matrix[size_t(data[a].owner) * w + k] : 0;
            }
        }
        #pragma unroll
        for (int a = 0; a < ahead; ++a) {
            if (first + a * tile_rows >= d) break;
            DenseStep s = data[a];
            unsigned parity = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int k = lane + j * 32;
                if (k < w) parity ^= values[a][j] & residual[k];
            }
            unsigned sum = __reduce_xor_sync(full, parity);
            if (!lane) equations[warp] = s.mask | ((__popc(sum) & 1u) << tile_rows);
            __syncthreads();
            if (!t) {
                unsigned bits = 1u << tile_rows;
                #pragma unroll
                for (int j = 0; j < tile_rows; ++j)
                    bits |= (__popc(equations[j] & bits) & 1u) << j;
                correction = bits;
            }
            __syncthreads();
            if (s.owner >= 0 && (correction & (1u << warp))) {
                if (!lane) hard[s.variable] ^= true;
                if (lane < 4) {
                    unsigned id = (s.detectors >> (16 * lane)) & 65535u;
                    if (id < unsigned(d)) atomicXor(residual + id / 32, 1u << (id % 32));
                }
            }
            __syncthreads();
        }
    }
}
}  // namespace

extern "C" int detector_solve_packed(cudaStream_t stream, int b, int d, int m,
                                     const unsigned *matrix, const int *owners,
                                     const int *pivots, const int64_t *order,
                                     const Packed *packed, void *storage,
                                     const bool *rhs, bool *hard) {
    if (d < 512 || d > 4096 || m <= 8192) return cudaErrorInvalidValue;
    auto *scratch = static_cast<DenseStep *>(storage);
    int w = (d + 31) / 32;
    dense_steps<<<dim3((d + 7) / 8, b), 256, 0, stream>>>(
        scratch, matrix, owners, pivots, order, packed, d, m, w);
    dense_apply<<<b, tile_rows * 32, w * 4, stream>>>(scratch, matrix, rhs, hard, d, m, w);
    return cudaGetLastError();
}

// Capability marker prevents old binaries from truncating 32-bit indices.
extern "C" int detector_wide_four() { return 1; }

// Older callers can still supply the original full-width allocation.
extern "C" int detector_packed_panel_words(int d) {
    static_assert(short_panel * sizeof(unsigned) >= sizeof(DenseStep));
    return short_row(d) ? short_panel : panel;
}

extern "C" int detector_forward(cudaStream_t stream, int b, int d, int m, int edges,
                               unsigned *matrix, int *owners, int *leads, const int64_t *rank,
                               const int64_t *vars, const int64_t *checks,
                               const int *columns, const int *starts, unsigned *tiles,
                               const int64_t *order, Packed *packed) {
    int w = (d + 31) / 32;
    int stride = min(panel, (m + 31) / 32);
    int warps = min(8, 12288 / (w + 1));
    if (!warps || (packed && stride != panel)) return cudaErrorInvalidConfiguration;
    // At large widths a slow row pins the scratch of every warp in its
    // block. Release each row independently when its pivot is published.
    if (d >= 32768) warps = 1;
    if (packed && short_row(d)) {
        stride = short_panel;
        // Large batches already supply enough independent warps. Smaller
        // blocks release scratch earlier when only a few long rows remain.
        if (size_t(b) * d >= 65536) warps = 2;
    }
    if (edges) pack<<<dim3((edges + 255) / 256, b), 256, 0, stream>>>(
            tiles, rank, vars, checks, edges, d, m, stride);
    dim3 grid((d + warps - 1) / warps, b);
    int bytes = warps * (w + 1) * 4;
    if (packed && d > 65535) {
        auto wide = reinterpret_cast<uint4 *>(packed);
        reorder<<<dim3((m + 255) / 256, b), 256, 0, stream>>>(wide, order, columns, starts, d, m);
        eliminate<true, uint4><<<grid, warps * 32, bytes, stream>>>(
            matrix, owners, leads, tiles, order, wide, columns, starts, d, m, w, stride);
    } else if (packed) {
        reorder<<<dim3((m + 255) / 256, b), 256, 0, stream>>>(packed, order, columns, starts, d, m);
        if (short_row(d)) {
            eliminate_short<<<grid, warps * 32, bytes, stream>>>(
                matrix, owners, leads, tiles, order, packed, d, m, w, stride);
        } else {
            eliminate<true><<<grid, warps * 32, bytes, stream>>>(
                matrix, owners, leads, tiles, order, packed, columns, starts, d, m, w, stride);
        }
    } else {
        eliminate<false><<<grid, warps * 32, bytes, stream>>>(
            matrix, owners, leads, tiles, order, static_cast<const Packed *>(nullptr), columns, starts, d, m, w, stride);
    }
    return cudaGetLastError();
}

extern "C" int detector_solve_small_panel(cudaStream_t stream, int b, int d, int m, const unsigned *matrix,
                             const int *owners, const int *pivots, const int64_t *order,
                             const int *columns, const int *starts, const bool *rhs, bool *hard) {
    // One short detector system. Reuse the dense triangular panel solver
    // without changing the default crossover for other shapes or batches.
    if (b != 1 || d < tile_rows || d >= 512) return cudaErrorInvalidValue;
    int w = (d + 31) / 32;
    solve_panel<false><<<1, tile_rows * 32, w * 4, stream>>>(
        matrix, owners, pivots, order, columns, starts, rhs, hard, d, m, w);
    return cudaGetLastError();
}

extern "C" int detector_solve(cudaStream_t stream, int b, int d, int m, const unsigned *matrix,
                             const int *owners, const int *pivots, const int64_t *order,
                             const int *columns, const int *starts, const bool *rhs, bool *hard) {
    int w = (d + 31) / 32;
    // Keep the scalar pivot path for small graphs and near the shared-memory limit.
    if (d >= 512 && w + 96 <= 12288) {
        solve_panel<false><<<b, tile_rows * 32, w * 4, stream>>>(
            matrix, owners, pivots, order, columns, starts, rhs, hard, d, m, w);
    } else {
        solve<<<b, threads, w * 4, stream>>>(
            matrix, owners, pivots, order, columns, starts, rhs, hard, d, m, w);
    }
    return cudaGetLastError();
}

extern "C" int hybrid_forward(cudaStream_t stream, int b, int d, int m, int capacity,
                              unsigned *pool, SparseRow *rows, int *owners, int *leads,
                              const int64_t *rank, const int64_t *vars, const int64_t *offsets,
                              const int *columns, const int *starts, int *queue,
                              const int64_t *order, uint4 *packed, int *counts, int *used) {
    int w = (d + 31) / 32;
    reorder<<<dim3((m + 255) / 256, b), 256, 0, stream>>>(packed, order, columns, starts, d, m);
    nominate<<<dim3((d + 7) / 8, b), 256, 0, stream>>>(offsets, vars, rank, owners, leads, rows, d, m);
    compact<<<dim3((d + 255) / 256, b), 256, 0, stream>>>(owners, leads, queue, counts, d, m);
    hybrid<false><<<dim3(d, b), 32, (w + 1) * 4, stream>>>(
        pool, rows, owners, leads, packed, queue, counts, used, d, m, w, capacity);
    return cudaGetLastError();
}

extern "C" int hybrid_retry(cudaStream_t stream, int d, int m, int capacity,
                            unsigned *pool, int *owners, int *leads, const uint4 *packed,
                            int *used) {
    int w = (d + 31) / 32;
    clear_retry<<<(max(d,m) + 255) / 256, 256, 0, stream>>>(owners, leads, d, m, used, capacity);
    hybrid<true><<<d, 32, (w + 1) * 4, stream>>>(
        pool, nullptr, owners, leads, packed, nullptr, nullptr, used, d, m, w, capacity);
    return cudaGetLastError();
}

extern "C" int hybrid_solve(cudaStream_t stream, int b, int d, int m, int capacity,
                            const unsigned *pool, const int *owners, const int *pivots,
                            const int64_t *order, const int *columns, const int *starts,
                            const bool *rhs, bool *hard, const SparseRow *rows, const int *used) {
    solve_panel<false><<<b, tile_rows * 32, ((d + 31) / 32) * 4, stream>>>(
        pool, owners, pivots, order, columns, starts, rhs, hard, d, m, (d + 31) / 32,
        rows, used, capacity);
    return cudaGetLastError();
}

extern "C" int paged_forward(cudaStream_t stream, int b, int d, int m, int capacity,
                              unsigned *pool, SparseRow *rows, int *owners, int *leads,
                              const int64_t *rank, const int64_t *vars, const int64_t *offsets,
                              const int *columns, const int *starts, int *queue,
                              const int64_t *order, uint4 *packed, int *counts, int *used) {
    int w = (d + 31) / 32;
    reorder<<<dim3((m + 255) / 256, b), 256, 0, stream>>>(packed, order, columns, starts, d, m);
    nominate<<<dim3((d + 7) / 8, b), 256, 0, stream>>>(offsets, vars, rank, owners, leads, rows, d, m);
    compact<<<dim3((d + 255) / 256, b), 256, 0, stream>>>(owners, leads, queue, counts, d, m);
    hybrid<false, true><<<dim3(d, b), 32, (w + 1) * 4, stream>>>(
        pool, rows, owners, leads, packed, queue, counts, used, d, m, w, capacity, offsets, vars, rank);
    return cudaGetLastError();
}

extern "C" int paged_solve(cudaStream_t stream, int b, int d, int m, int capacity,
                            const unsigned *pool, const int *owners, const int *pivots,
                            const int64_t *order, const int *columns, const int *starts,
                            const bool *rhs, bool *hard, const SparseRow *rows, const int *used,
                            const uint4 *packed) {
    solve_panel<true><<<b, tile_rows * 32, ((d + 31) / 32) * 4, stream>>>(
        pool, owners, pivots, order, columns, starts, rhs, hard, d, m, (d + 31) / 32,
        rows, used, capacity, packed);
    return cudaGetLastError();
}

extern "C" int compact_forward(cudaStream_t stream, int b, int d, int m, int capacity,
                              unsigned *pool, SparseRow *rows, int *owners, int *leads,
                              const int *rank, const int64_t *vars, const int64_t *offsets,
                              const int *columns, const int *starts, int *queue,
                              const int64_t *order, uint4 *packed, int *counts, int *used) {
    int w = (d + 31) / 32;
    reorder<<<dim3((m + 255) / 256, b), 256, 0, stream>>>(packed, order, columns, starts, d, m);
    nominate<<<dim3((d + 7) / 8, b), 256, 0, stream>>>(offsets, vars, rank, owners, leads, rows, d, m);
    compact<<<dim3((d + 255) / 256, b), 256, 0, stream>>>(owners, leads, queue, counts, d, m);
    hybrid<false, true, int><<<dim3(d, b), 32, (w + 1) * 4, stream>>>(
        pool, rows, owners, leads, packed, queue, counts, used, d, m, w, capacity, offsets, vars, rank);
    return cudaGetLastError();
}


// Panel dependencies depend only on the echelon form. Compute them across
// all pivots before the serial sweep over residuals starts.
namespace {
struct Step {
    int owner, variable, count;
    unsigned dependencies;
    uint4 detectors;
};

__device__ unsigned coefficient(const SparseRow &row, const unsigned *pool, unsigned bit) {
    unsigned word = bit / 32;
    if (row.count < 0)
        return page_word(pool + size_t(~row.count) * page_words, row.index[0], word) >> (bit % 32);
    for (int j = 0; j < row.count; ++j)
        if (row.index[j] == word) return row.value[j] >> (bit % 32);
    return 0;
}

__global__ void prepare_steps(Step *steps, const int *pivots, const int *owners,
                              const int64_t *order, const SparseRow *rows,
                              const unsigned *pool, const uint4 *packed,
                              const int *used, int capacity, int d, int m) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    size_t shot = blockIdx.y;
    if (i >= d || used[shot] > capacity) return;
    int k = pivots[shot * d + i];
    if (k < 0) {
        if (!lane) steps[shot * d + i] = {-1, -1, 0, 0, {}};
        return;
    }
    int owner = owners[shot * m + k];
    const SparseRow &row = rows[shot * d + owner];
    int count = row.count;
    if (count == 1 && __popc(row.value[0]) == 1) {
        // An identity row needs just one bit of the changing residual.
        owner = row.index[0] * 32 + __ffs(row.value[0]) - 1;
        count = 0;
    }
    unsigned bit = 0;
    int position = i % tile_rows;
    if (lane < position) {
        uint4 c = packed[shot * m + pivots[shot * d + i - position + lane]];
        if (!count) {
            unsigned x = owner;
            bit = c.x == x || c.y == x || c.z == x || c.w == x;
        } else {
            pool += shot * capacity * page_words;
            bit = coefficient(row, pool, c.x) ^ coefficient(row, pool, c.y)
                ^ coefficient(row, pool, c.z) ^ coefficient(row, pool, c.w);
        }
    }
    unsigned mask = __ballot_sync(full, bit & 1);
    if (!lane)
        steps[shot * d + i] = {owner, int(order[shot * m + k]), count, mask, packed[shot * m + k]};
}

__global__ void apply_steps(const Step *steps, const SparseRow *rows, const unsigned *pool,
                            const int *used, const bool *rhs, bool *hard,
                            int capacity, int d, int m, int w) {
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    size_t shot = blockIdx.x;
    if (used[shot] > capacity) return;
    steps += shot * d;
    rows += shot * d;
    pool += shot * capacity * page_words;
    rhs += shot * d;
    hard += shot * m;
    extern __shared__ unsigned residual[];
    __shared__ unsigned equations[tile_rows];
    __shared__ unsigned correction;
    for (int i = t; i < w * 32; i += blockDim.x) {
        unsigned bits = __ballot_sync(full, i < d && rhs[i]);
        if (!lane) residual[i / 32] = bits;
    }
    __syncthreads();
    for (int base = 0; base < d; base += tile_rows) {
        if (steps[base].variable < 0) break;
        Step s = base + warp < d ? steps[base + warp] : Step{-1, -1, 0, 0, {}};
        unsigned sum = 0;
        if (s.variable >= 0) {
            if (!s.count) {
                sum = (residual[s.owner / 32] >> (s.owner % 32)) & 1;
            } else {
                const SparseRow &row = rows[s.owner];
                if (s.count < 0) {
                    const unsigned *page = pool + size_t(~s.count) * page_words;
                    for (unsigned i = 0; i < row.index[0]; ++i, page += page_words) {
                        unsigned word = page[0] + lane;
                        if (word < w) sum ^= page[1 + lane] & residual[word];
                    }
                } else if (lane < s.count) {
                    sum = row.value[lane] & residual[row.index[lane]];
                }
                sum = __reduce_xor_sync(full, sum);
            }
        }
        if (!lane) equations[warp] = s.dependencies | ((__popc(sum) & 1u) << tile_rows);
        __syncthreads();
        if (!t) {
            unsigned bits = 1u << tile_rows;
            #pragma unroll
            for (int j = 0; j < tile_rows; ++j)
                bits |= (__popc(equations[j] & bits) & 1u) << j;
            correction = bits;
        }
        __syncthreads();
        if (s.variable >= 0 && (correction & (1u << warp))) {
            if (!lane) hard[s.variable] ^= true;
            uint4 c = s.detectors;
            unsigned bit = lane == 0 ? c.x : lane == 1 ? c.y : lane == 2 ? c.z : c.w;
            if (lane < 4 && bit < d) atomicXor(residual + bit / 32, 1u << (bit % 32));
        }
        __syncthreads();
    }
}
}  // namespace

extern "C" int parallel_solve(cudaStream_t stream, int b, int d, int m, int capacity,
                              const unsigned *pool, const int *owners, const int *pivots,
                              const int64_t *order, const int *, const int *,
                              const bool *rhs, bool *hard, const SparseRow *rows,
                              const int *used, const uint4 *packed, Step *steps) {
    int w = (d + 31) / 32;
    prepare_steps<<<dim3((d + 7) / 8, b), 256, 0, stream>>>(
        steps, pivots, owners, order, rows, pool, packed, used, capacity, d, m);
    apply_steps<<<b, tile_rows * 32, w * 4, stream>>>(
        steps, rows, pool, used, rhs, hard, capacity, d, m, w);
    return cudaGetLastError();
}

namespace {
// One row, at most 32 sorted runs. Absolute IEEE-754 bit patterns are
// monotone on nonnegative doubles. Keep all 63 magnitude bits and use the
// original column index as a separate tie-breaker in both directions.
constexpr int run_size = 256;
using Magnitude = unsigned long long;

__device__ Magnitude order_key(double x, bool descending) {
    Magnitude key = __double_as_longlong(x) & 0x7fffffffffffffffULL;
    // All NaNs belong to one bucket. The caller independently rejects
    // nonfinite input, but the permutation must still be well formed.
    if (key > 0x7ff0000000000000ULL) key = 0x7fffffffffffffffULL;
    return descending ? ~key : key;
}

__device__ bool precedes(Magnitude a, int i, Magnitude b, int j) {
    return a < b || (a == b && i < j);
}

__global__ void sorted_runs(const double *values, int m, bool descending, int64_t *out) {
    __shared__ Magnitude keys[run_size];
    __shared__ int ids[run_size];
    int t = threadIdx.x, pos = blockIdx.x * run_size + t;
    int id = pos;
    Magnitude key = pos < m ? order_key(values[pos], descending) : ~0ULL;
    // Padded ids exceed all valid ids, including zero keys in reverse order.
    #pragma unroll
    for (int span = 2; span <= run_size; span *= 2) {
        #pragma unroll
        for (int step = span / 2; step; step /= 2) {
            Magnitude other;
            int peer;
            if (step < 32) {
                other = __shfl_xor_sync(full, key, step);
                peer = __shfl_xor_sync(full, id, step);
            } else {
                keys[t] = key;
                ids[t] = id;
                __syncthreads();
                other = keys[t ^ step];
                peer = ids[t ^ step];
                __syncthreads();
            }
            bool want_min = ((t & span) == 0) == ((t & step) == 0);
            if (precedes(other, peer, key, id) == want_min) {
                key = other;
                id = peer;
            }
        }
    }
    if (pos < m) out[pos] = id;
}

// Each input's merged position is its local rank plus the number of
// strictly earlier keys in the sibling run. Unique ids prevent write ties.
__global__ void merge_runs(const double *values, int m, bool descending,
                           const int64_t *src, int64_t *dst, int span) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    int id = src[i];
    Magnitude key = order_key(values[id], descending);
    int base = i & ~(span - 1);
    int sibling = base ^ span;
    int lo = sibling, hi = min(sibling + span, m);
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        int peer = src[mid];
        if (precedes(order_key(values[peer], descending), peer, key, id))
            lo = mid + 1;
        else
            hi = mid;
    }
    dst[min(base, sibling) + (i - base) + (lo - sibling)] = id;
}
}  // namespace

extern "C" int detector_order(cudaStream_t stream, int m, int descending,
                             const double *values, int64_t *out, int64_t *scratch) {
    if (m < 1 || m > 8192) return cudaErrorInvalidValue;
    int passes = 0;
    for (int span = run_size; span < m; span *= 2) ++passes;
    auto src = (passes & 1) ? scratch : out;
    int blocks = (m + run_size - 1) / run_size;
    sorted_runs<<<blocks, run_size, 0, stream>>>(values, m, descending, src);
    for (int span = run_size; span < m; span *= 2) {
        auto dst = src == out ? scratch : out;
        merge_runs<<<blocks, run_size, 0, stream>>>(values, m, descending, src, dst, span);
        src = dst;
    }
    return cudaGetLastError();
}
