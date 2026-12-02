#undef ACOMPUTE_VERSION
#define ACOMPUTE_VERSION 10500
#include "sparse/fused_v41_hs64.cuh"
#include "ppu/sparse_native_fp8_attention.cuh"
#include "ppuxx/decode/get_decoding_sched_meta/small_v41_split.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct DirectFp8Params : FusedSplitKVParams<false, true> {
    template<typename KT, bool ExtraFP4>
    static __forceinline__ __device__ void load_q(
        const DirectFp8Params& p, int token, int head_tile, char* smem, int tid) {
        const auto* q = static_cast<const cutlass::bfloat16_t*>(p.q_ptr)
            + token * p.stride_q_token;
        const float* rope = p.cos_sin_cache + int64_t(__ldg(p.token_positions + token)) * 64;
        #pragma unroll
        for (int v = tid; v < KT::kBlockM * 32; v += 512) {
            const int head = v % KT::kBlockM;
            const int dim = v / KT::kBlockM * 16;
            const int source_head = head_tile * KT::kBlockM + head;
            const auto* src = q + ((dim / 16) * 64 + source_head) * 16;
            auto* dst = reinterpret_cast<cute::uint128_t*>(smem + splitkv::native_offset_fp8<KT::kBlockM>(head, dim));
            if (dim < 448) {
                *dst = sparse_native_fp8::load_bf16_as_fp8_16(src);
            } else {
                const uint4 a = reinterpret_cast<const uint4*>(src)[0];
                const uint4 b = reinterpret_cast<const uint4*>(src)[1];
                cute::uint128_t packed;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const auto* bf = reinterpret_cast<const cutlass::bfloat16_t*>(i < 4 ? &a : &b);
                    const int pair = (dim - 448) / 2 + i;
                    const int j = (i & 3) * 2;
                    float2 x = splitkv::apply_rope({float(bf[j]), float(bf[j + 1])},
                        __ldg(rope + pair), __ldg(rope + pair + 32));
                    reinterpret_cast<uint16_t*>(&packed)[i] = flash::fp8x2_from_float(x.x, x.y);
                }
                *dst = packed;
            }
        }
    }
};

// The native H64 dispatch verifies contiguous physical cache rows in both pools.
// With a one-token page, the physical token ID is also the row offset.
struct FlatFp8Params : DirectFp8Params {
    static constexpr int page_block_size = 1, extra_page_block_size = 1;
    static constexpr int64_t k_batch_stride = 528, extra_k_batch_stride = 288;
    static constexpr int seqlen_q = 64, ngroups = 64, real_heads = 64;
    static constexpr int topk = 128, extra_topk = 512;
    int64_t num_blocks, extra_num_blocks;

    // A PV lane owns four consecutive output channels for each of its heads.
    // Retain them through inverse RoPE and scale reduction, then write one word.
    template<typename KT, typename AccO, typename Softmax>
    static __forceinline__ __device__ void store_output(
        const FlatFp8Params& p, int token, int, char* smem, AccO& acc, Softmax& softmax) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        using namespace cute;
        static_assert(KT::AtomLayoutQ == 4 && KT::AtomLayoutP == 2 && KT::kNWarps == 16);
        constexpr int kWarpsPerGroup = KT::kNWarps / KT::AtomLayoutP;
        const int tid = threadIdx.x;
        const int warp = tid / 32;
        const int lane = tid % 32;
        auto* valid = reinterpret_cast<int*>(smem);
        auto* partial = reinterpret_cast<float*>(valid + 64);
        if (warp < 4 && lane % 4 == 0) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int head = warp * 16 + i * 8 + lane / 4;
                const float lse = softmax.lse(i);
                valid[head] = (__float_as_uint(lse) & 0x7f800000u) != 0x7f800000u;
                p.lse_out[int64_t(token) * 64 + head] = lse;
            }
        }
        __syncthreads();
        // Use the same V-direct column permutation and coordinate map as the
        // generic FP32 staging store. Each pair then lies within one lane.
        flash::permute_output_fp8(acc);
        auto coords = typename KT::TiledMmaStoreEpiO{}.get_thread_slice(tid).partition_C(
            make_identity_tensor(make_shape(Int<64>{}, Int<512>{})));
        static_assert(decltype(size<0>(acc))::value == 8 && decltype(size<1>(acc))::value == 2);
        const float* rope = p.cos_sin_cache + int64_t(__ldg(p.token_positions + token)) * 64;
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int v = r * 2;
                const int head = get<0>(coords(v, m, 0));
                const bool live = valid[head];
                float amax = 1.e-4f;
                #pragma unroll
                for (int n = 0; n < size<2>(acc); ++n) {
                    const int col = get<1>(coords(v, m, n));
                    #pragma unroll
                    for (int pair = 0; pair < 2; ++pair) {
                        const int i = v + 4 * pair;
                        float2 x{live ? acc(i, m, n) : 0.f, live ? acc(i + 1, m, n) : 0.f};
                        if (col >= 448) {
                            const int j = (col - 448) / 2 + pair;
                            x = splitkv::apply_rope(x, __ldg(rope + j), -__ldg(rope + j + 32));
                        }
                        acc(i, m, n) = x.x;
                        acc(i + 1, m, n) = x.y;
                        amax = fmaxf(amax, fmaxf(fabsf(x.x), fabsf(x.y)));
                    }
                }
                amax = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(amax)));
                if (lane == 0) {
                    partial[(head / 8) * kWarpsPerGroup + warp / KT::AtomLayoutP] = amax;
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int v = r * 2;
                const int head = get<0>(coords(v, m, 0));
                const int group = head / 8;
                // Each warp derives the inverse from the same eight maxima.
                const float x = lane < kWarpsPerGroup ? partial[group * kWarpsPerGroup + lane] : 1.e-4f;
                const float amax = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(x)));
                const float scale = output::quant_scale(amax, OutputFormat::FP8);
                if (warp / KT::AtomLayoutP == 0 && lane == 0) {
                    reinterpret_cast<float*>(p.out_sf)[token * p.stride_out_sf_token
                        + group * p.stride_out_sf_group] = scale;
                }
                const float inv = 1.f / scale;
                #pragma unroll
                for (int n = 0; n < size<2>(acc); ++n) {
                    const int col = get<1>(coords(v, m, n));
                    const uint32_t lo = splitkv::pack_output_pair(
                        OutputFormat::FP8, acc(v, m, n) * inv, acc(v + 1, m, n) * inv);
                    const uint32_t hi = splitkv::pack_output_pair(
                        OutputFormat::FP8, acc(v + 4, m, n) * inv, acc(v + 5, m, n) * inv);
                    const int64_t offset = int64_t(token) * 32768 + (head / 8) * 4096
                        + (col / 32) * 256 + (head % 8) * 32 + col % 32;
                    *reinterpret_cast<uint32_t*>(p.out_fp8 + offset) = lo | (hi << 16);
                }
            }
        }
#endif
    }
};

struct PackedScaleParams : FlatFp8Params {
    static constexpr bool per_token_scale = false;
    template<typename KT, typename AccO, typename Softmax>
    static __forceinline__ __device__ void store_output(const PackedScaleParams& p, int token, int tile,
        char* smem, AccO& acc, Softmax& softmax) {
        splitkv::store_output<KT>(p, token, tile, smem, acc, softmax);
    }
};

struct HalfHeadParams : FlatFp8Params {
    template<class KT, class AccO, class Softmax>
    static __forceinline__ __device__ void store_output(const HalfHeadParams& p, int token, int tile,
        char* smem, AccO& acc, Softmax& softmax) {
        splitkv::store_output<KT>(p, token, tile, smem, acc, softmax);
    }
};
template<bool Split>
using CoreParams = std::conditional_t<Split, DirectFp8Params, FlatFp8Params>;

using Fp8KT = splitkv::Traits<64, true, cutlass::float_e4m3_t>;
// Eight QK warps preserve the four-way reduction of each H64 head. All
// sixteen PV warps are available to each half. KV tiles stay in their original order.
using Head32KT = Flash_fwd_kernel_traits<512, 32, 64, 16, true, false, cutlass::float_e4m3_t,
    512, true, false, 2, 1, 64, 2, 8, true>;

template<class KT, bool CheckMainOnly = false, class P>
__forceinline__ __device__ void compute_fp8_row(const P& p, int row, int head_tile) {
    const int main = p.topk_len_ptr ? max(0, min(128, p.topk_len_ptr[row])) : 128;
    const int extra = p.extra_topk_len_ptr ? max(0, min(512, p.extra_topk_len_ptr[row])) : 512;
    if constexpr (CheckMainOnly) {
        if (main == 128 && extra == 0) {
            flash::compute_attn_fp8_sparse_splitkv<KT, true, false, false, false, true, true>(
                p, row, 0, head_tile, 0, 0, 2, true, 128, 2, 0);
            return;
        }
    }
    if (main == 128 && extra == 512) {
        flash::compute_attn_fp8_sparse_splitkv<KT, true, true, false, false, true, true>(
            p, row, 0, head_tile, 0, 0, 10, true, 128, 2, 512);
        return;
    }
    const int first = max(1, (main + 63) / 64);
    flash::compute_attn_fp8_sparse_splitkv<KT, true, true, false, false, true, true>(
        p, row, 0, head_tile, 0, 0, first + (extra + 63) / 64, true, main, first, extra);
}
__global__ void __launch_bounds__(512, 1, 1)
fused_decode_h64_fp8_tail_heads(__grid_constant__ const HalfHeadParams p, int leading) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    const int id = blockIdx.x;
    if (id < leading) {
        compute_fp8_row<Fp8KT>(static_cast<const FlatFp8Params&>(p), id, 0);
    } else {
        compute_fp8_row<Head32KT>(p, leading + (id - leading) / 2, (id - leading) % 2);
    }
#endif
}

template<class P, bool FixedFull>
__global__ void __launch_bounds__(512, 1, 1)
fused_decode_h64_fp8_row_kernel(__grid_constant__ const P p) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    if constexpr (FixedFull) {
        flash::compute_attn_fp8_sparse_splitkv<Fp8KT, true, true, false, false, true, true>(
            p, blockIdx.x, 0, 0, 0, 0, 10, true, 128, 2, 512);
    } else {
        compute_fp8_row<Fp8KT, true>(p, blockIdx.x, 0);
    }
#endif
}

// Missing lengths imply the physical widths for every row. Device-provided
// lengths can change between graph replays, so evaluate those inside the CTA.
template<class P>
auto select_fp8_row_kernel(const Params& params) {
    return !params.topk_length && !params.extra_topk_length
        ? fused_decode_h64_fp8_row_kernel<P, true>
        : fused_decode_h64_fp8_row_kernel<P, false>;
}

template<bool Split>
__global__ void __launch_bounds__(512, 1, 1)
fused_decode_h64_fp8_direct_kernel(__grid_constant__ const CoreParams<Split> p) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    if constexpr (Split) {
        const auto tile = flashmla::small_v41_split::locate(
            blockIdx.x, p.b, p.num_sm_parts, p.topk_len_ptr, p.extra_topk_len_ptr,
            blockIdx.x == 0 && threadIdx.x < 32, p.num_splits_ptr);
        if (tile.row == p.b) return;
        flash::compute_attn_fp8_sparse_splitkv<Fp8KT, true, true, false, true, true, true>(
            p, tile.row, 0, 0, blockIdx.x, tile.begin, tile.end,
            tile.begin == 0 && tile.end == tile.total, tile.main, tile.main_tiles, tile.extra);
    } else {
        compute_fp8_row<Fp8KT>(p, blockIdx.x, 0);
    }
#endif
}

template<bool Split>
void launch_fp8_core(const Params& params, const SplitKVParams& split) {
    CoreParams<Split> p{};
    static_cast<FusedSplitKVParams<false, true>&>(p) =
        make_fused_decode_params<64, false, true, true>(params, split);
    if constexpr (!Split) {
        p.num_blocks = int64_t(params.num_blocks) * params.page_block_size;
        p.extra_num_blocks = int64_t(params.extra_num_blocks) * params.extra_page_block_size;
    }
    // The whole-row epilogue uses the retired Q staging area for its flags and maxima.
    // The split kernel also serves complete rows via its generic FP32 output staging.
    constexpr size_t stage = Split ? splitkv::kSmemBytesRequired<Fp8KT>()
                                   : Fp8KT::kSmemSizeQK + Fp8KT::kSmemCrossCut;
    constexpr size_t bytes = stage + 64 * 2 * sizeof(int);
    if constexpr (!Split) {
        // One CTA per leading row, two disjoint 32-head CTAs per trailing row.
        // At larger grids the end wave accounts for too little of the launch;
        // wide mixed-length tails also lose the benefit of splitting heads.
        constexpr int wave = 39;
        const int tail = params.s_q % wave;
        if (params.s_q > wave && params.s_q < 5 * wave && tail > 0 && tail <= 12) {
            HalfHeadParams hp{};
            static_cast<FlatFp8Params&>(hp) = p;
            constexpr size_t half_bytes = splitkv::kSmemBytesRequired<Head32KT>() + 64 * 2 * sizeof(int);
            constexpr size_t tail_bytes = std::max(bytes, half_bytes);
            auto kernel = fused_decode_h64_fp8_tail_heads;
            C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, tail_bytes));
            kernel<<<params.s_q + tail, 512, tail_bytes, params.stream>>>(hp, params.s_q - tail);
            CHECK_CUDA_KERNEL_LAUNCH();
            return;
        }
    }
    auto kernel = [&] {
        if constexpr (Split) return fused_decode_h64_fp8_direct_kernel<true>;
        else return select_fp8_row_kernel<FlatFp8Params>(params);
    }();
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    const int grid = Split ? std::min(split.num_sm_parts, 10 * params.s_q) : params.s_q;
    kernel<<<grid, 512, bytes, params.stream>>>(p);
    CHECK_CUDA_KERNEL_LAUNCH();
}

void run_fused_decode_h64_fp8_direct(const Params& params) {
    if (params.per_token_scale) {
        launch_fp8_core<false>(params, {});
        return;
    }
    PackedScaleParams p{};
    static_cast<FusedSplitKVParams<false, true>&>(p) =
        make_fused_decode_params<64, false, true, true>(params, {});
    p.num_blocks = int64_t(params.num_blocks) * params.page_block_size;
    p.extra_num_blocks = int64_t(params.extra_num_blocks) * params.extra_page_block_size;
    constexpr size_t bytes = splitkv::kSmemBytesRequired<Fp8KT>() + 64 * 2 * sizeof(int);
    auto kernel = select_fp8_row_kernel<PackedScaleParams>(params);
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    kernel<<<params.s_q, 512, bytes, params.stream>>>(p);
    CHECK_CUDA_KERNEL_LAUNCH();
}

void run_fused_decode_h64_fp8_split(const Params& params, const SplitKVParams& split) {
    launch_fp8_core<true>(params, split);
    combine::Params c{};
    c.s_q = params.s_q;
    c.h_q = 64;
    c.arch = params.arch;
    c.output_format = params.output_format;
    c.num_sm_parts = split.num_sm_parts;
    c.num_splits = split.num_splits;
    c.lse_accum = split.lse_accum;
    c.o_accum = split.o_accum;
    c.attn_sink = params.attn_sink;
    c.token_positions = params.token_positions;
    c.cos_sin_cache = params.cos_sin_cache;
    c.out_fp8 = params.out_fp8;
    c.out_sf = params.out_sf;
    c.lse = params.lse;
    c.per_token_scale = true;
    c.stride_out_sf_token = params.stride_out_sf_token;
    c.stride_out_sf_group = params.stride_out_sf_group;
    c.stride_out_sf_word = params.stride_out_sf_word;
    c.stream = params.stream;
    combine::run_fused_norm_rope_attn_rope_cast_combine_kernel(c);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
