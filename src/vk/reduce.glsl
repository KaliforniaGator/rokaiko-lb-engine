// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Tree sums over a 64-thread workgroup, for NT values per thread at once.
shared float red[NT * 64];

// After the call, red[t * 64] holds the sum of every thread's acc[t].
void reduce_nt(float acc[NT], uint tid) {
    for (uint t = 0u; t < NT; t++) red[t * 64u + tid] = acc[t];
    for (uint s = 32u; s > 0u; s >>= 1) {
        barrier();
        if (tid < s)
            for (uint t = 0u; t < NT; t++) red[t * 64u + tid] += red[t * 64u + tid + s];
    }
    barrier();
}
