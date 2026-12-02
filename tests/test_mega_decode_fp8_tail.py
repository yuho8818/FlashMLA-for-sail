"""Compare the same query heads in the H64 row and H32 tail kernels."""
from unittest import SkipTest
import torch


@torch.inference_mode()
def test_h64_fp8_tail_preserves_sink_rounding():
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        raise SkipTest("requires the M890P FP8 decode kernel")
    from flash_mla.fused_norm_rope_attn_rope_cast import decode
    from fused_norm_rope_attn_rope_cast.quant import KVCacheLayout, quantize_k_cache

    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(3174)
    rows, tail = 51, 12

    def random(shape, dtype):
        return torch.randn(shape, device=device, dtype=dtype, generator=rng)

    main = quantize_k_cache(random((2, 256, 1, 512), torch.bfloat16) * 0.1, KVCacheLayout.V41_FP8Sparse)
    extra = quantize_k_cache(random((8, 64, 1, 512), torch.bfloat16) * 0.1, KVCacheLayout.V41_FP4Sparse)
    q = random((rows, 64, 512), torch.bfloat16)
    q = q.view(rows, 64, 32, 16).transpose(1, 2).contiguous().reshape_as(q)
    pos = torch.arange(rows, dtype=torch.int32, device=device)
    rope = random((rows, 64), torch.float32)
    main_idx, extra_idx = [
        torch.randint(512, (rows, width), device=device, dtype=torch.int32, generator=rng)
        for width in (128, 512)
    ]
    for length in (1, 512):
        main_len = torch.full_like(pos, min(length, 128))
        extra_len = torch.full_like(pos, length)
        for _ in range(12):
            sink = random((64,), torch.float32) * 3

            def run(start):
                return decode(
                    False, 0., pos[start:], False, 64, rope, 8, 4096, False, False, False,
                    q[start:], main, main_idx[start:], 512 ** -0.5, attn_sink=sink,
                    topk_length=main_len[start:], extra_k_cache=extra,
                    extra_indices_in_kvcache=extra_idx[start:], extra_topk_length=extra_len[start:],
                    fp8_compute=True,
                )

            # 51 rows put the final 12 into the split-head tail; 39 rows form one full wave.
            for actual, reference in zip(run(0), run(tail)):
                assert torch.equal(
                    actual[-tail:].contiguous().view(torch.uint8),
                    reference[-tail:].contiguous().view(torch.uint8),
                )


if __name__ == "__main__":
    test_h64_fp8_tail_preserves_sink_rounding()
