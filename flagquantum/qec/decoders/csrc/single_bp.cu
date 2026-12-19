// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0
// Experimental FP64 single-row graph. Preserve check and variable order.
#include <cuda_runtime.h>
#include <cstdint>

__device__ double bound(double v) {
    constexpr double limit = 1.0 - 1e-12;
    return fmin(limit, fmax(-limit, v));
}

// Share tangents within a check. Keep the sequential product order for each
// exclusion, including exact zero factors. The final pass checks parity only.
__global__ void check_row(const int64_t *offset, const int64_t *vars, const bool *bits,
                          const bool *selected, const double *messages,
                          double *incoming, int *bad, int step) {
    __shared__ double tangent[512];
    int c=blockIdx.x, t=threadIdx.x;
    int first=offset[c], n=offset[c+1]-first, edge=first+t;
    if (t<n && step<8) tangent[t]=messages[edge];
    int mismatch=__syncthreads_count(t<n && selected[vars[edge]]);
    if (!t && ((mismatch & 1) != bits[c])) atomicExch(bad+step,1);
    if (step==8 || t>=n) return;
    double value=bits[c] ? -1.0 : 1.0;
    for(int j=0;j<n;++j) if(j!=t) value*=tangent[j];
    incoming[edge]=2.0*atanh(bound(value));
}

__global__ void variable_row(int m, const int *starts, const int64_t *edges,
                             const double *priors, const double *incoming, double *messages,
                             double *totals, bool *selected, const int *bad, int step) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m) return;
    int a=starts[i], b=starts[i+1];
    double sum=priors[i];
    for(int j=a;j<b;++j) sum+=incoming[edges[j]];
    totals[i]=sum;
    bool active=true;
    for(int j=0;j<=step;++j) active=active && bad[j];
    if(active) selected[i]=sum<0;
    for(int j=a;j<b;++j) {
        int k=edges[j];
        messages[k]=bound(tanh(0.5*fmin(64.0,fmax(-64.0,sum-incoming[k]))));
    }
}

__global__ void finish(const int *bad, int *iterations, bool *ok) {
    int i=0;
    while(i<=8 && bad[i]) ++i;
    *iterations=min(i,8);
    *ok=i<=8;
}

extern "C" int run_bp(cudaStream_t stream, int d, int m, int width,
                      const int64_t *offset, const int64_t *vars, const bool *bits,
                      bool *selected, double *messages, double *incoming, int *bad,
                      const int *starts, const int64_t *edges, const double *priors,
                      double *totals, int *iterations, bool *ok) {
    for(int step=0;step<=8;++step) {
        check_row<<<d,width,0,stream>>>(offset,vars,bits,selected,messages,incoming,bad,step);
        if(step<8) variable_row<<<(m+127)/128,128,0,stream>>>(m,starts,edges,priors,incoming,messages,totals,selected,bad,step);
    }
    finish<<<1,1,0,stream>>>(bad,iterations,ok);
    return cudaGetLastError();
}
