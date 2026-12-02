#pragma once

namespace flashmla::small_v41_split {

struct Tile {
    int row, split, begin, end, main, extra, main_tiles, total;
};

// Used for H64 128/512 top-k on 39 CUs. All lanes of a warp must request the same slot.
__forceinline__ __device__ Tile locate(int slot, int rows, int num_sm_parts,
        const int* main_lengths, const int* extra_lengths, bool publish, int* prefixes,
        int* clamped_main = nullptr, int* clamped_extra = nullptr) {
    // Up to seven rows, at most ten KV tiles each. With the scheduler's
    // five-tile row overhead, a partition has at most three useful tiles
    // and cannot start a second row. Reproduce its splits without a
    // separate metadata launch. Every warp computes the same small prefix.
    const int lane = threadIdx.x & 31;
    const bool live = lane < rows;
    const int main_len = live && main_lengths ? max(0, min(128, main_lengths[lane])) : 128;
    const int extra_len = live && extra_lengths ? max(0, min(512, extra_lengths[lane])) : 512;
    const int first = max(1, (main_len + 63) / 64);
    const int tiles = live ? first + (extra_len + 63) / 64 : 0;
    int work = live ? tiles + 5 : 0;
    #pragma unroll
    for (int offset = 4; offset; offset /= 2)
        work += __shfl_xor_sync(0xffffffff, work, offset);
    work = __shfl_sync(0xffffffff, work, 0);
    const int chunk = (work + num_sm_parts - 1) / num_sm_parts;
    const int parts = (tiles + chunk - 1) / chunk;
    int prefix = parts;
    #pragma unroll
    for (int offset = 1; offset < 8; offset *= 2) {
        const int prev = __shfl_up_sync(0xffffffff, prefix, offset);
        if (lane >= offset) prefix += prev;
    }
    if (publish && live) {
        prefixes[lane + 1] = prefix;
        if (clamped_main) clamped_main[lane] = main_len;
        if (clamped_extra) clamped_extra[lane] = extra_len;
        if (lane == 0) prefixes[0] = 0;
    }
    const unsigned owners = __ballot_sync(0xffffffff, live && slot < prefix);
    if (!owners) return {rows, 0, 0, 0, 0, 0, 0, 0};
    const int row = __ffs(owners) - 1;
    const int start = __shfl_sync(0xffffffff, prefix - parts, row);
    const int begin = (slot - start) * chunk;
    const int total = __shfl_sync(0xffffffff, tiles, row);
    const int end = min(total, begin + chunk);
    const int main = __shfl_sync(0xffffffff, main_len, row);
    const int extra = __shfl_sync(0xffffffff, extra_len, row);
    const int main_tiles = __shfl_sync(0xffffffff, first, row);
    return {row, slot - start, begin, end, main, extra, main_tiles, total};
}

} // namespace flashmla::small_v41_split
