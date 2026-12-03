"""Exercise the M890P opt-in BF16 schedule and its per-query stable replay."""
import os
from pathlib import Path
import subprocess
import sys
from unittest import SkipTest

import torch


@torch.inference_mode()
def check_bounded_rows():
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    rows = 256
    device = "cuda"
    main = torch.full((1, 64, 1, 528), 0x38, dtype=torch.uint8, device=device)
    main[..., 512:] = 127  # E4M3 1 times E8M0 1.
    extra = torch.full((1, 128, 1, 288), 0x44, dtype=torch.uint8, device=device)
    extra[..., 256:] = 0x38  # E2M1 2 times E4M3 1.
    main_ids = torch.full((rows, 128), -1, dtype=torch.int32, device=device)
    extra_ids = torch.full((rows, 512), -1, dtype=torch.int32, device=device)
    main_ids[:, 5] = 0
    extra_ids[:, -1] = 0
    main_ids[0] = -1
    extra_ids[0] = -1
    pos = torch.zeros(rows, dtype=torch.int32, device=device)
    rope = torch.zeros(1, 64, dtype=torch.float32, device=device)
    rope[:, :32] = 1
    sink = torch.zeros(64, dtype=torch.float32, device=device)
    q = torch.zeros(rows, 64, 512, dtype=torch.bfloat16, device=device)

    def run():
        return decode(False, 1e-4, pos, False, 64, rope, 8, 32, True, True, True,
                      q, main, main_ids, 1 / 512, attn_sink=sink, extra_k_cache=extra,
                      extra_indices_in_kvcache=extra_ids, fp8_compute=False)

    def check(result, main_value=1):
        codes, scales, lse = result
        # Q is uniform within each head. The sink adds a third, zero-valued item.
        per_head = q.view(rows, 32, 64, 16)[:, 0, :, 0].float()
        logits = torch.stack((main_value * per_head, 2 * per_head, torch.zeros_like(per_head)), dim=-1)
        probabilities = logits.softmax(dim=-1)
        expected = (main_value * probabilities[..., 0] + 2 * probabilities[..., 1]).bfloat16().float()
        expected_lse = logits[..., :2].logsumexp(dim=-1)
        expected[0] = 0
        expected_lse[0] = torch.inf
        exponent = (expected.clamp_min(1e-4) / 448).log2().ceil()
        byte = (expected / exponent.exp2()).to(torch.float8_e4m3fn).view(torch.uint8)
        actual_codes = codes.view(torch.uint8).reshape(rows, 8, 16, 8, 32)
        actual_codes = actual_codes.transpose(2, 3).reshape(rows, 64, 512)
        torch.testing.assert_close(actual_codes, byte[..., None].expand_as(actual_codes))
        actual_scales = scales.contiguous().view(torch.uint8).reshape(rows, 8, 16, 8)
        actual_scales = actual_scales.transpose(2, 3).reshape(rows, 64, 16)
        torch.testing.assert_close(actual_scales, (exponent + 127).byte()[..., None].expand_as(actual_scales))
        torch.testing.assert_close(lse, expected_lse, rtol=1e-5, atol=2e-5)

    from torch.profiler import ProfilerActivity, profile
    run()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        result = run()
        torch.cuda.synchronize()
    assert any("fused_hs64_bounded_softmax_decode_kernel" in e.name for e in prof.events())
    check(result)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = run()
    for head, gain in ((0, 64), (57, -64), (57, 1)):
        q.zero_()
        q.view(rows, 32, 64, 16)[1::2, :, head, :].fill_(gain)
        graph.replay()
        check(replayed)
    # A cached key can also cause replay with small Q.
    q.fill_(1)
    main[0, 0, 0, 512:] = 133
    graph.replay()
    check(replayed, main_value=64)

    # All ten tiles are live. Distinct head scores and a changing mix of signed
    # extra tiles make a probability read from the wrong head group observable.
    main[0, 0, 0, 512:] = 127
    extra[0, 1, 0, :256] = 0xCC  # Two negative E2M1 values per byte.
    main_ids.zero_()
    gains = torch.tensor([-2, 1, -1, 2], device=device, dtype=torch.float32).repeat_interleave(16)
    q.view(rows, 32, 64, 16).copy_(gains[None, None, :, None])
    for shift in (0, 3, 7):
        positive_tiles = 1 + (torch.arange(rows, device=device) + shift) % 7
        negative = torch.arange(8, device=device)[None, :] >= positive_tiles[:, None]
        extra_ids.view(rows, 8, 64).copy_(negative.roll(shift, dims=1)[:, :, None])
        graph.replay()
        codes, scales, lse = replayed
        logits = torch.stack((gains, 2 * gains, -2 * gains), dim=1)
        counts = torch.stack((torch.full_like(positive_tiles, 128), positive_tiles * 64,
                              (8 - positive_tiles) * 64), dim=1).float()
        weights = logits.exp()[None, :, :] * counts[:, None, :]
        torch.testing.assert_close(lse, weights.sum(-1).log(), rtol=1e-5, atol=2e-5)
        expected = (weights[:, :, 0] + 2 * (weights[:, :, 1] - weights[:, :, 2])) / (1 + weights.sum(-1))
        scale = (scales.contiguous().view(torch.uint8).float() - 127).exp2().reshape(rows, 8, 16, 8)
        scale = scale.transpose(2, 3).reshape(rows, 64, 16)
        actual = codes.float().reshape(rows, 8, 16, 8, 32).transpose(2, 3).reshape(rows, 64, 16, 32)
        torch.testing.assert_close(actual * scale[..., None], expected[:, :, None, None].expand_as(actual),
                                   rtol=0.065, atol=0.004)


def test_bounded_softmax_decode_graph():
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        raise SkipTest("requires M890P BF16 decode")
    # Dispatch configuration is cached on first use in each process.
    env = dict(os.environ, FLASH_MLA_BF16_DECODE_BOUNDED_SOFTMAX="1")
    subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, check=True)


if __name__ == "__main__":
    check_bounded_rows()
