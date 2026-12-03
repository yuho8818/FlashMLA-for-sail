#include <cstdlib>
#include "sparse/fused_v41_hs64.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

template<bool Norm, bool ExtraFP4, int MainCapacity, flashmla::dsa::hs64::Hs64Worklist Worklist, int Arch, bool FloatKV, bool PerTokenScale>
struct FusedHs64PackedTraits
    : FusedHs64Traits<Norm, std::conditional_t<ExtraFP4,
        flashmla::dsa::hs64::Hs64PackedDecode<MainCapacity, Worklist, Arch, FloatKV>,
        flashmla::dsa::hs64::Hs64PackedFp8ExtraWorklist<MainCapacity, Worklist>>,
        ExtraFP4 || (!Norm && MainCapacity == 128 &&
            Worklist != flashmla::dsa::hs64::Hs64Worklist::Batch), false, PerTokenScale> {
    static_assert(Arch == 89 || (!Norm && ExtraFP4 && MainCapacity == 128 && !PerTokenScale));
    // Flat uses 39 CTAs, so its next query always selects the other RoPE slot.
    static constexpr bool kCachePrefillRope =
        Arch == 89 && !Norm && ExtraFP4 && MainCapacity == 128 && PerTokenScale &&
        Worklist == flashmla::dsa::hs64::Hs64Worklist::Flat;
    static constexpr bool kFp8LeaderPrefetch =
        !Norm && !ExtraFP4 && MainCapacity == 128 && Worklist == flashmla::dsa::hs64::Hs64Worklist::Flat;
};

template<bool FloatKV>
struct FusedHs64CheckedPackedTraits : FusedHs64PackedTraits<
    false, true, 128, flashmla::dsa::hs64::Hs64Worklist::Single, 89, FloatKV, false> {};

template<bool FloatKV>
struct FusedHs64BoundedSoftmaxTraits : FusedHs64PackedTraits<
    false, true, 128, flashmla::dsa::hs64::Hs64Worklist::Single, 89, FloatKV, false> {};
template<bool FloatKV>
struct FusedHs64SplitProbabilityTraits : FusedHs64PackedTraits<
    false, true, 128, flashmla::dsa::hs64::Hs64Worklist::Single, 89, FloatKV, false> {};

}

namespace flashmla::dsa::hs64 {

template<bool FloatKV>
using Hs64CheckedRows = fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64CheckedPackedTraits<FloatKV>;
template<bool FloatKV> inline constexpr bool kHs64PrecomputedRowOffsets<Hs64CheckedRows<FloatKV>> = true;
template<bool FloatKV> inline constexpr int kPackedMain<Hs64CheckedRows<FloatKV>> = 128;
template<bool FloatKV> inline constexpr Hs64Worklist kWorklist<Hs64CheckedRows<FloatKV>> = Hs64Worklist::Single;
template<bool FloatKV> inline constexpr bool kHs64Wg1DirectPeerMax<Hs64CheckedRows<FloatKV>> = true;
template<bool FloatKV> inline constexpr bool kSplitEvenFp4<Hs64PackedExtraStep<Hs64CheckedRows<FloatKV>>> = true;

template<bool FloatKV>
using BoundedSoftmax = fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64BoundedSoftmaxTraits<FloatKV>;
template<bool F> inline constexpr int kPackedMain<BoundedSoftmax<F>> = 128;
template<bool F> inline constexpr Hs64Worklist kWorklist<BoundedSoftmax<F>> = Hs64Worklist::Single;
template<bool F> inline constexpr bool kHs64Wg1DirectPeerMax<BoundedSoftmax<F>> = true;
template<bool F> inline constexpr bool kSplitEvenFp4<Hs64PackedExtraStep<BoundedSoftmax<F>>> = true;
template<bool F> inline constexpr bool kHs64BoundedSoftmax<BoundedSoftmax<F>> = true;
template<bool F> inline constexpr bool kSplitLocalProbabilityGroup<Hs64PackedExtraStep<BoundedSoftmax<F>>> = true;
template<bool FloatKV>
using Hs64SplitProbability = fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64SplitProbabilityTraits<FloatKV>;
template<bool FloatKV> inline constexpr int kPackedMain<Hs64SplitProbability<FloatKV>> = 128;
template<bool FloatKV> inline constexpr Hs64Worklist kWorklist<Hs64SplitProbability<FloatKV>> = Hs64Worklist::Single;
template<bool FloatKV> inline constexpr bool kHs64Wg1DirectPeerMax<Hs64SplitProbability<FloatKV>> = true;
template<bool FloatKV> inline constexpr bool kSplitEvenFp4<Hs64PackedExtraStep<Hs64SplitProbability<FloatKV>>> = true;

template<bool FloatKV> inline constexpr bool kSplitLocalProbabilityGroup<Hs64PackedExtraStep<Hs64SplitProbability<FloatKV>>> = true;

// Only full extra-tile transitions in the complete-query H64 packed kernel.
template<bool FloatKV>
inline constexpr bool kHs64Wg1DirectPeerMax<
    fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64PackedTraits<
        false, true, 128, Hs64Worklist::Single, 89, FloatKV, false>> = true;

template<bool FloatKV>
inline constexpr bool kSplitEvenFp4<Hs64PackedExtraStep<
    fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64PackedTraits<
        false, true, 128, Hs64Worklist::Single, 89, FloatKV, false>>> = true;

template<bool Norm, bool ExtraFP4, int MainCapacity, Hs64Worklist Worklist, int Arch, bool FloatKV, bool PerTokenScale>
inline constexpr int kPackedMain<fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64PackedTraits<Norm, ExtraFP4, MainCapacity, Worklist, Arch, FloatKV, PerTokenScale>> = MainCapacity;

template<bool Norm, bool ExtraFP4, int MainCapacity, Hs64Worklist Worklist, int Arch, bool FloatKV, bool PerTokenScale>
inline constexpr Hs64Worklist kWorklist<fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64PackedTraits<Norm, ExtraFP4, MainCapacity, Worklist, Arch, FloatKV, PerTokenScale>> = Worklist;

}

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

template<typename T>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel(
    __grid_constant__ const typename T::FusedParams params) {
#if ACOMPUTE_VERSION == 10000 || ACOMPUTE_VERSION >= 10500
    if constexpr (T::kArch == (ACOMPUTE_VERSION == 10000 ? 80 : 89)) {
        if constexpr (T::kFusedPackedFp4) {
            // The packed launcher flattens queries and fixes these capacities.
            typename T::FusedParams fixed = params;
            fixed.q_orig = 1;
            fixed.seqlen_q = fixed.ngroups = T::kBlockM;
            fixed.h = 1;
            fixed.topk = flashmla::dsa::hs64::kPackedMain<T>;
            fixed.extra_topk = 512;
            flashmla::dsa::hs64::hs64_attention<T, true>(fixed);
        } else {
            flashmla::dsa::hs64::hs64_attention<T, true>(params);
        }
    }
#endif
}

template<typename Bounded, typename Stable>
__global__ void __launch_bounds__(512, 1, 1)
fused_hs64_bounded_softmax_decode_kernel(typename Stable::FusedParams params) {
#if ACOMPUTE_VERSION >= 10500
    params.q_orig = 1;
    params.seqlen_q = params.ngroups = Stable::kBlockM;
    params.h = 1;
    params.topk = 128;
    params.extra_topk = 512;
    flashmla::dsa::hs64::hs64_attention<Bounded, true>(params);
    __syncthreads();

    // Reuse retired dynamic shared memory. The attention body occupies 256 KiB.
    extern __shared__ char wksp_buf[];
    volatile unsigned* vote = reinterpret_cast<volatile unsigned*>(wksp_buf);
    if (threadIdx.x < Stable::kBlockM) {
        const float* row_lse = static_cast<const float*>(params.softmax_lse_ptr) + blockIdx.z * Stable::kBlockM;
        const bool nonfinite = (__float_as_uint(row_lse[threadIdx.x]) & 0x7fffffffu) >= 0x7f800000u;
        const unsigned any_nonfinite = __any_sync(0xffffffffu, nonfinite);
        if ((threadIdx.x & 31) == 0) vote[threadIdx.x / 32] = any_nonfinite;
    }
    __syncthreads();
    const bool replay = vote[0] || vote[1];
    __syncthreads();  // All readers must retire before the stable body reuses shared memory.
    if (replay) flashmla::dsa::hs64::hs64_attention<Stable, true>(params);
#endif
}

template<typename T>
static void launch_fused_hs64_wi(
    const typename T::FusedParams& params, int grid_rows, hggcStream_t stream) {
    constexpr size_t bytes = sizeof(typename T::SharedMemoryPlan);
    auto kernel = &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<T>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    kernel<<<dim3(1, 1, grid_rows), T::NUM_THREADS, bytes, stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<int Arch>
inline constexpr int kFusedHs64PackedSmCount = Arch == 80 ? 20 : 39;

template<bool Norm, bool ExtraFP4, int MainCapacity, flashmla::dsa::hs64::Hs64Worklist Worklist,
         int Arch, bool FloatKV, bool PerTokenScale>
static void launch_fused_hs64_packed(const FusedHs64Params<PerTokenScale>& params, hggcStream_t stream) {
    using T = FusedHs64PackedTraits<Norm, ExtraFP4, MainCapacity, Worklist, Arch, FloatKV, PerTokenScale>;
    const int grid_rows = Worklist == flashmla::dsa::hs64::Hs64Worklist::Single
        ? params.b : kFusedHs64PackedSmCount<Arch>;
    if constexpr (!Norm && ExtraFP4 && MainCapacity == 128 && Arch == 89 && !PerTokenScale &&
                  Worklist == flashmla::dsa::hs64::Hs64Worklist::Single) {
        // These full-width schedules were measured on tightly packed cache rows.
        const bool measured_layout = params.page_block_size == 64 && params.extra_page_block_size == 128 &&
            params.k_batch_stride == 64 * 528 && params.extra_k_batch_stride == 128 * 288;
        if (measured_layout && params.topk == 128 && params.extra_topk == 512 &&
            !params.topk_len_ptr && !params.extra_topk_len_ptr) {
            if (params.b == 256) {
                static const bool use_bounded_softmax = [] {
                    const char* value = std::getenv("FLASH_MLA_BF16_DECODE_BOUNDED_SOFTMAX");
                    return value && value[0] == '1' && value[1] == '\0';
                }();
                if (use_bounded_softmax) {
                    using Bounded = FusedHs64BoundedSoftmaxTraits<FloatKV>;
                    constexpr size_t bytes = sizeof(typename T::SharedMemoryPlan);
                    static_assert(sizeof(typename Bounded::SharedMemoryPlan) == bytes);
                    auto kernel = &fused_hs64_bounded_softmax_decode_kernel<Bounded, T>;
                    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
                    kernel<<<dim3(1, 1, grid_rows), T::NUM_THREADS, bytes, stream>>>(params);
                    CHECK_CUDA_KERNEL_LAUNCH();
                    return;
                }
            }
            if (params.b == 128) {
                launch_fused_hs64_wi<FusedHs64SplitProbabilityTraits<FloatKV>>(params, grid_rows, stream);
                return;
            }
            if (params.b == 512) {
                launch_fused_hs64_wi<FusedHs64CheckedPackedTraits<FloatKV>>(params, grid_rows, stream);
                return;
            }
        }
    }
    launch_fused_hs64_wi<T>(params, grid_rows, stream);
}

template<bool ExtraFP4, bool PerTokenScale>
static FusedHs64Params<PerTokenScale> make_fused_hs64_decode_params(const OutputParams<PerTokenScale>& p) {
    FusedHs64Params<PerTokenScale> params{};
    // Fused decode already flattens [B, Sq] and repeats lengths per query.
    params.b = p.s_q;
    params.q_orig = 1;
    params.seqlen_q = params.h_q = params.ngroups = 64;
    params.h = params.h_h_k_ratio = 1;
    params.d = params.d_v = 512;
    params.scale_softmax = p.sm_scale;
    params.scale_softmax_log2 = p.sm_scale_log2;
    params.q_ptr = const_cast<void*>(p.q);
    params.q_batch_stride = p.stride_q_s_q;
    params.q_row_stride = 512;
    params.k_ptr = const_cast<void*>(p.kv);
    params.k_batch_stride = p.stride_kv_s_kv;
    params.k_row_stride = 528;
    params.page_block_size = p.page_block_size;
    params.num_blocks = p.num_blocks;
    params.indices_ptr = const_cast<int32_t*>(p.indices);
    params.indices_batch_stride = p.stride_indices_s_q;
    params.topk_len_ptr = const_cast<int32_t*>(p.topk_length);
    params.topk = p.topk;
    params.extra_k_ptr = const_cast<void*>(p.extra_kv);
    params.extra_k_batch_stride = p.stride_extra_kv_block;
    params.extra_k_row_stride = ExtraFP4 ? 288 : 528;
    params.extra_page_block_size = p.extra_page_block_size;
    params.extra_num_blocks = p.extra_num_blocks;
    params.extra_indices_ptr = const_cast<int32_t*>(p.extra_indices);
    params.extra_indices_batch_stride = p.stride_extra_indices_s_q;
    params.extra_topk_len_ptr = const_cast<int32_t*>(p.extra_topk_length);
    // An absent extra stream must also disable the generic loader's lookahead.
    params.extra_topk = p.extra_kv ? p.extra_topk : -1;
    params.attn_sink_ptr = const_cast<float*>(p.attn_sink);
    params.o_ptr = p.out_fp8;
    // The shared HS64 body expresses output strides in BF16 elements.
    params.o_row_stride = p.output_format == OutputFormat::BF16
        ? 512 : 512 / sizeof(cutlass::bfloat16_t);
    params.o_batch_stride = 64 * params.o_row_stride;
    params.softmax_lse_ptr = p.lse;
    params.rms_norm_eps = p.rms_norm_eps;
    params.output_format = p.output_format;
    params.token_positions = p.token_positions;
    params.cos_sin_cache = p.cos_sin_cache;
    params.out_fp8 = p.out_fp8;
    params.out_sf = p.out_sf;
    params.stride_q_s_q = p.stride_q_s_q;
    params.stride_out_sf_token = p.stride_out_sf_token;
    params.stride_out_sf_group = p.stride_out_sf_group;
    params.stride_out_sf_word = p.stride_out_sf_word;
    return params;
}

// Keep generic KV addressing (kPackedMain == 0); only query ownership differs.
template<int Arch, bool FloatKV, bool PerTokenScale, bool RowUnits = (Arch == 89)>
struct FusedHs64DirectTraits : FusedHs64Traits<false,
    flashmla::dsa::hs64::Hs64Traits<512, true, Arch, true, true>, true, false, PerTokenScale> {
    using Base = FusedHs64Traits<false,
        flashmla::dsa::hs64::Hs64Traits<512, true, Arch, true, true>, true, false, PerTokenScale>;
    using SharedMemoryPlan = typename Base::SharedMemoryPlan;
    static_assert(!PerTokenScale || Arch == 89);
    static constexpr bool kFusedDirectQueries = true;
    static constexpr bool kUseRowUnits = RowUnits;
    static constexpr bool kV41FloatKV = FloatKV;
    // Consecutive owned queries alternate the existing two RoPE slots.
    static constexpr bool kCachePrefillRope = PerTokenScale;
    static constexpr bool kDeferPrefillSink = true;
    static_assert(Base::kPrefillSinkOffset + 64 * sizeof(float) <= offsetof(SharedMemoryPlan, smem_sP));
};
template<int Arch, bool FloatKV, bool PerTokenScale>
static void run_fused_hs64_direct_output(const OutputParams<PerTokenScale>& p, int grid_rows) {
    using T = FusedHs64DirectTraits<Arch, FloatKV, PerTokenScale>;
    static_assert(T::kQBarrierThreads == 512);
    const FusedHs64Params<PerTokenScale> params = make_fused_hs64_decode_params<true>(p);
    if constexpr (Arch == 89) {
        if (flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                p.num_blocks, p.page_block_size, 528, 8, p.stride_kv_s_kv) &&
            (!p.extra_kv || flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                p.extra_num_blocks, p.extra_page_block_size, 288, 4, p.stride_extra_kv_block))) {
            if constexpr (!PerTokenScale) {
                if (p.output_format == OutputFormat::FP8 && p.page_block_size == 64 &&
                    p.extra_page_block_size == 128 && p.stride_kv_s_kv == 64 * 528 &&
                    p.stride_extra_kv_block == 128 * 288 && p.extra_kv) {
                    launch_fused_hs64_packed<false, true, 128, flashmla::dsa::hs64::Hs64Worklist::Single,
                                             Arch, FloatKV>(params, p.stream);
                    return;
                }
            }
            using Narrow = FusedHs64DirectTraits<Arch, FloatKV, PerTokenScale, false>;
            launch_fused_hs64_wi<Narrow>(params, grid_rows, p.stream);
            return;
        }
    }
    launch_fused_hs64_wi<T>(params, grid_rows, p.stream);
}

template<bool Norm, bool ExtraFP4, int Arch, bool FloatKV, bool PerTokenScale>
static void run_fused_hs64_packed_output(const OutputParams<PerTokenScale>& p) {
    const FusedHs64Params<PerTokenScale> params = make_fused_hs64_decode_params<ExtraFP4>(p);
    using flashmla::dsa::hs64::Hs64Worklist;
    if constexpr (Arch == 89) {
        if (p.topk == 256) {
            launch_fused_hs64_packed<Norm, ExtraFP4, 256, Hs64Worklist::Batch, Arch, FloatKV>(
                params, p.stream);
            return;
        }
    }
    constexpr int flat_waves = ExtraFP4 && !Norm && PerTokenScale ? 2 :
        (ExtraFP4 && (Norm || PerTokenScale) ? 6 : 8);
    if (p.s_q >= flat_waves * kFusedHs64PackedSmCount<Arch>) {
        launch_fused_hs64_packed<Norm, ExtraFP4, 128, Hs64Worklist::Flat, Arch, FloatKV>(
            params, p.stream);
    } else {
        launch_fused_hs64_packed<Norm, ExtraFP4, 128, Hs64Worklist::Single, Arch, FloatKV>(
            params, p.stream);
    }
}

void run_fused_norm_rope_attn_rope_cast_decode_hs64_direct(const Params& p, int grid_rows) {
    if (p.arch == 89) {
        if (p.per_token_scale)
            run_fused_hs64_direct_output<89, true>(OutputParams<true>{p}, grid_rows);
        else
            run_fused_hs64_direct_output<89, true>(OutputParams<false>{p}, grid_rows);
    } else if (p.v41_float_kv) {
        run_fused_hs64_direct_output<80, true>(OutputParams<false>{p}, grid_rows);
    } else {
        run_fused_hs64_direct_output<80, false>(OutputParams<false>{p}, grid_rows);
    }
}

template<bool Norm, bool ExtraFP4>
void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed(const Params& p) {
    if constexpr (!Norm && ExtraFP4) {
        if (p.arch == 80) {
            if (p.v41_float_kv)
                run_fused_hs64_packed_output<Norm, ExtraFP4, 80, true>(OutputParams<false>{p});
            else
                run_fused_hs64_packed_output<Norm, ExtraFP4, 80, false>(OutputParams<false>{p});
            return;
        }
    }
    if (p.per_token_scale)
        run_fused_hs64_packed_output<Norm, ExtraFP4, 89, true>(OutputParams<true>{p});
    else
        run_fused_hs64_packed_output<Norm, ExtraFP4, 89, true>(OutputParams<false>{p});
}

template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<false, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<true, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<false, true>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<true, true>(const Params&);

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
