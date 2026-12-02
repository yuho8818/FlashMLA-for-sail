"""Check packed H64 decode with an analytic single-value attention problem."""
from unittest import SkipTest

import torch


@torch.inference_mode()
def test_h64_fp8_packed_scale():
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        raise SkipTest("requires the M890P FP8 decode kernel")
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    device = "cuda"
    rows = 7  # A non-multiple of four exercises the padded scale stride.
    main = torch.zeros((1, 64, 1, 528), dtype=torch.uint8, device=device)
    extra = torch.zeros((1, 128, 1, 288), dtype=torch.uint8, device=device)
    col = torch.arange(512, device=device)
    values = (1 + col % 8).float() * torch.where(col % 2 == 0, 1, -1)
    values *= torch.exp2((col // 32 % 9 - 4).float())
    main[0, 0, 0, :512] = values.to(torch.float8_e4m3fn).view(torch.uint8)
    main[0, 0, 0, 512:] = 127
    q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16, device=device)
    pos = torch.zeros(rows, dtype=torch.int32, device=device)
    rope = torch.zeros((1, 64), dtype=torch.float32, device=device)
    rope[:, :32] = 1
    lengths = torch.tensor([1, 0, 128, 128, 2, 65, 1], dtype=torch.int32, device=device)
    indices = torch.full((rows, 128), -1, dtype=torch.int32, device=device)
    indices[:, 0] = 0
    indices[3, 0] = -1
    indices[4, 1] = 0
    extra_indices = torch.full((rows, 512), -1, dtype=torch.int32, device=device)
    sink = torch.tensor([-torch.inf, 0, torch.inf, -torch.inf] * 16, dtype=torch.float32, device=device)
    out, sf, lse = decode(
        False, 1e-4, pos, False, 64, rope, 8, 32, True, True, True, q, main, indices, 1.,
        attn_sink=sink, topk_length=lengths, extra_k_cache=extra,
        extra_indices_in_kvcache=extra_indices, extra_topk_length=pos, fp8_compute=True,
    )

    n = torch.tensor([1, 0, 1, 0, 2, 1, 1], dtype=torch.float32, device=device)
    weights = (n[:, None] / (n[:, None] + sink.exp())).nan_to_num()
    expected = weights[:, :, None, None] * values.view(1, 1, 16, 32)
    expected[n == 0] = 0.
    exponent = (expected.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil()
    codes = (expected / exponent.exp2().unsqueeze(-1)).to(torch.float8_e4m3fn)
    codes = codes.view(rows, 8, 8, 16, 32).transpose(2, 3).reshape_as(out)
    scale_bytes = (exponent + 127).to(torch.uint8).view(rows, 8, 8, 16).transpose(2, 3)
    assert sf.dtype == torch.int32 and sf.stride() == (1, 256, 8)
    assert torch.equal(sf.contiguous().view(torch.uint8), scale_bytes.reshape(rows, 8, 128))
    assert torch.equal(out.view(torch.uint8), codes.view(torch.uint8))
    assert torch.isposinf(lse[n == 0]).all()
    torch.testing.assert_close(lse[n != 0], n[n != 0].log()[:, None].expand(-1, 64))


@torch.inference_mode()
def test_packed_decode_uses_e4m3_query_rounding():
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        raise SkipTest("requires the M890P FP8 decode kernel")
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    # 1.0625 is exact in BF16 and rounds to 1.0 in E4M3. With two
    # keys (all zeros and all ones), LSE distinguishes the two QK paths.
    device = "cuda"
    rows = 39
    q = torch.full((rows, 64, 512), 1.0625, dtype=torch.bfloat16, device=device)
    main = torch.zeros((1, 64, 1, 528), dtype=torch.uint8, device=device)
    main[0, 1, 0, :512] = 0x38  # E4M3 1.0
    main[..., 512:] = 127
    extra = torch.zeros((1, 128, 1, 288), dtype=torch.uint8, device=device)
    indices = torch.full((rows, 128), -1, dtype=torch.int32, device=device)
    indices[:, 0], indices[:, 1] = 0, 1
    extra_indices = torch.full((rows, 512), -1, dtype=torch.int32, device=device)
    rope = torch.zeros((1, 64), dtype=torch.float32, device=device)
    rope[:, :32] = 1
    pos = torch.zeros(rows, dtype=torch.int32, device=device)
    for fp8, score in ((True, 1.), (False, 1.0625)):
        _, _, lse = decode(
            False, 1e-4, pos, False, 64, rope, 8, 32, True, True, True, q, main, indices,
            1 / 512, extra_k_cache=extra, extra_indices_in_kvcache=extra_indices, fp8_compute=fp8,
        )
        expected = torch.nn.functional.softplus(torch.full_like(lse, score))
        torch.testing.assert_close(lse, expected, atol=1e-5, rtol=1e-5)
