"""Check physical token bounds for the H64 BF16 paged decode kernel."""
from unittest import SkipTest
import math

import torch


@torch.inference_mode()
def check_bf16_packed_pages(rows, *, implicit_lengths):
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        raise SkipTest("requires M890P BF16 decode")
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    device = "cuda"
    # Allocate backing guard pages so that an incorrectly accepted index
    # produces a detectable value without reading outside the allocation.
    main = torch.zeros((6, 64, 1, 528), device=device, dtype=torch.uint8)[:3]
    extra = torch.zeros((4, 128, 1, 288), device=device, dtype=torch.uint8)[:3]
    main[-1, -1, 0, :512] = 0x38  # E4M3 1
    main[-1, -1, 0, 512:] = 127    # E8M0 1
    extra[-1, -1, 0, :256] = 0x44  # two E2M1 values of 2
    extra[-1, -1, 0, 256:] = 0x38
    indices = torch.full((rows, 128), -1, dtype=torch.int32, device=device)
    extra_indices = torch.full((rows, 512), -1, dtype=torch.int32, device=device)
    for index, extent in ((indices, 3 * 64), (extra_indices, 3 * 128)):
        index[:, 0] = extent - 1
        index[:, 1] = extent
    q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16, device=device)
    pos = torch.zeros(rows, dtype=torch.int32, device=device)
    rope = torch.zeros((1, 64), dtype=torch.float32, device=device)
    rope[:, :32] = 1
    sink = torch.zeros(64, dtype=torch.float32, device=device)
    mode = torch.arange(rows, device=device) % 4
    main_len = torch.where(mode < 2, 2, 0).int()
    extra_len = torch.where(mode % 2 == 0, 2, 0).int()

    if implicit_lengths:
        # Noncontiguous rows, last valid token in the final tile, and a guard-page ID.
        def full_width_ids(width, extent, selected):
            ids = torch.full((rows, width + 8), -1, dtype=torch.int32, device=device)[:, :width]
            ids[:, 0] = extent
            ids[selected, -1] = extent - 1
            return ids
        indices = full_width_ids(128, 3 * 64, mode < 2)
        extra_indices = full_width_ids(512, 3 * 128, mode % 2 == 0)
        main_len, extra_len = None, None

    def run():
        return decode(False, 1e-4, pos, False, 64, rope, 8, 32, True, True, True,
                      q, main, indices, 1., attn_sink=sink, topk_length=main_len,
                      extra_k_cache=extra, extra_indices_in_kvcache=extra_indices,
                      extra_topk_length=extra_len, fp8_compute=False)

    def check(output, values, logsum):
        codes, scales, lse = output
        expected = torch.tensor(values, dtype=torch.float32, device=device)[mode]
        exponent = torch.ceil(torch.log2(expected.clamp_min(1e-4) / 448))
        expected_codes = (expected / exponent.exp2()).to(torch.float8_e4m3fn).view(torch.uint8)
        torch.testing.assert_close(codes.view(torch.uint8), expected_codes[:, None, None].expand_as(codes))
        scale_bytes = scales.contiguous().view(torch.uint8)
        torch.testing.assert_close(scale_bytes, (exponent + 127).byte()[:, None, None].expand_as(scale_bytes))
        expected_lse = torch.tensor(logsum, dtype=torch.float32, device=device)[mode]
        torch.testing.assert_close(lse, expected_lse[:, None].expand_as(lse), rtol=0, atol=1e-6)

    check(run(), [1., .5, 1., 0.], [math.log(2), 0., 0., math.inf])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    if implicit_lengths:
        indices[:, -1] = -1
        extra_indices[:, -1] = 3 * 128 - 1
    else:
        main_len.zero_()
        extra_len.fill_(512)
    graph.replay()
    check(captured, [1.] * 4, [0.] * 4)


def test_bf16_packed_64_128_pages():
    check_bf16_packed_pages(64, implicit_lengths=False)


def test_bf16_packed_full_row_offsets():
    check_bf16_packed_pages(512, implicit_lengths=True)


@torch.inference_mode()
def test_bf16_packed_fp4_tile_handoff():
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        raise SkipTest("requires M890P BF16 decode")
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    device = "cuda"
    rows = 64
    q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16, device=device)
    pos = torch.zeros(rows, dtype=torch.int32, device=device)
    rope = torch.zeros((1, 64), dtype=torch.float32, device=device)
    rope[:, :32] = 1
    sink = torch.zeros(64, dtype=torch.float32, device=device)
    main = torch.zeros((1, 64, 1, 528), dtype=torch.uint8, device=device)
    extra = torch.zeros((1, 128, 1, 288), dtype=torch.uint8, device=device)
    indices = torch.full((rows, 128), -1, dtype=torch.int32, device=device)
    extra_indices = torch.full((rows, 512), -1, dtype=torch.int32, device=device)

    # Distinguish the two halves and each successive tile. Select one token
    # per 64 indices. Zero queries give each selected token unit weight.
    tiles = torch.arange(8, device=device)
    high = (torch.arange(256, device=device) >= 128).int()
    nibbles = (tiles[:, None] + high[None, :] * 3) % 8
    extra[0, :8, 0, :256] = (nibbles * 17).byte()
    extra[0, :8, 0, 256:] = 0x38
    extra_indices[:, ::64] = tiles.int()
    counts = torch.tensor([0, 1, 3, 7, 8], device=device)[torch.arange(rows, device=device) % 5]
    codes, scales, lse = decode(
        False, 1e-4, pos, False, 64, rope, 8, 32, True, True, True,
        q, main, indices, 1., attn_sink=sink, extra_k_cache=extra,
        extra_indices_in_kvcache=extra_indices, extra_topk_length=(counts * 64).int(),
        fp8_compute=False,
    )
    palette = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.float32, device=device)
    values = palette[nibbles.long()].repeat_interleave(2, dim=1)
    selected = (tiles[None, :] < counts[:, None]).float()
    reference = ((selected @ values) / (counts[:, None] + 1)).bfloat16().float()
    reference = reference.reshape(rows, 1, 16, 32).expand(-1, 64, -1, -1)
    exponent = (reference.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil()
    expected_codes = (reference / exponent.exp2().unsqueeze(-1)).to(torch.float8_e4m3fn)
    expected_codes = expected_codes.reshape(rows, 8, 8, 16, 32).transpose(2, 3).reshape_as(codes)
    expected_scales = (exponent + 127).byte().reshape(rows, 8, 8, 16).transpose(2, 3)
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(scales.contiguous().view(torch.uint8), expected_scales.reshape(rows, 8, 128))
    expected_lse = counts.float().log().masked_fill(counts == 0, math.inf)
    torch.testing.assert_close(lse, expected_lse[:, None].expand_as(lse), atol=1e-6, rtol=0)


@torch.inference_mode()
def test_bf16_packed_probability_groups_on_graph_replay():
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        raise SkipTest("requires M890P BF16 decode")
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    # The implicit 128-row schedule splits the probability publish barrier by head.
    # Explicit full lengths compute the same row using the general schedule.
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(137)
    rows = 128
    q = torch.randn((rows, 64, 512), dtype=torch.bfloat16, device=device, generator=rng)
    positions = torch.zeros(rows, dtype=torch.int32, device=device)
    rope = torch.zeros((1, 64), dtype=torch.float32, device=device)
    rope[:, :32] = 1
    sink = torch.linspace(-1, 1, 64, dtype=torch.float32, device=device)
    main = torch.full((1, 64, 1, 528), 0x38, dtype=torch.uint8, device=device)
    main[..., 512:] = 127
    extra = torch.randint(0, 256, (2, 128, 1, 288), dtype=torch.uint8, device=device, generator=rng)
    extra[..., 256:] = 0x38
    ids = torch.randint(0, 64, (rows, 128), dtype=torch.int32, device=device, generator=rng)
    more = torch.randint(0, 256, (rows, 512), dtype=torch.int32, device=device, generator=rng)
    more[:, ::11] = -1
    main_len = torch.full((rows,), 128, dtype=torch.int32, device=device)
    extra_len = torch.full((rows,), 512, dtype=torch.int32, device=device)

    def run(explicit):
        return decode(
            False, 1e-4, positions, False, 64, rope, 8, 32, True, True, True,
            q, main, ids, 512**-0.5, attn_sink=sink,
            topk_length=main_len if explicit else None, extra_k_cache=extra,
            extra_indices_in_kvcache=more, extra_topk_length=extra_len if explicit else None,
            fp8_compute=False,
        )

    def compare(actual):
        for value, expected in zip(actual, run(True)):
            assert torch.equal(value.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))

    compare(run(False))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(False)
    for shift in (17, 63):
        more.copy_(more.roll(shift, dims=1))
        graph.replay()
        compare(captured)
