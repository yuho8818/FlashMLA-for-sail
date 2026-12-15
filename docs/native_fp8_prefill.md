# Native FP8 Mega prefill

`flash_mla.fused_norm_rope_attn_rope_cast.prefill(..., use_fp8_compute=True)`
enables fused native E4M3 QK/PV on PPU0015 (M890P). The default is BF16
compute. Build and install through the normal repository instructions.

## Contract

- Q is BF16 in the existing dim-16/head projection permutation. Query RoPE
  rounds to BF16 before E4M3 conversion. Optional Q RMSNorm scales the scores.
- KV is a raw E4M3 pool `[kv_rows, 1, 512]`, with a 16-byte-aligned base and
  row stride. This is distinct from a packed block-scaled KV cache.
- `q_scale` and `kv_scale` are positive, finite FP32 normal scalars, default
  1. Q is divided by its scale before quantization. QK and PV restore the
  input scales. Non-unit scales require `use_fp8_compute=True`.
- Supported shapes are H64/H128, D512, RoPE64 and top-k widths up to 2176.
  Indices outside the KV pool are masked. Per-query lengths are clamped to
  the index width. Sinks affect output normalization, excluding returned LSE.
- The four outputs are WV-permuted FP8 data, block32 packed
  UE8M0 or channel4096 FP32 scales, score maxima, and natural-log LSE.
  Empty rows return zero output, `max_logits=-inf` and `lse=+inf`.

## H64 streaming path

For channel4096 output, the fast path requires flat KV storage, unit Q
scale, 16-byte aligned Q rows and disabled Q RMSNorm. A 128-key window
uses K32 partial scores and FP32 PV accumulation. Other widths up to 768
use the streaming kernel. Wider inputs use a separate schedule.

Each streaming CTA processes one query across 64 heads. The CTA stages
64 KV rows at a time and splits the 512 channels into four panels. An
8 KiB spare lets the next tile fetch channels 256–383 during the current
QK computation. The last QK steps load V into registers. After the CTA
finishes reading the tile, the other three panels can be refilled while
softmax and PV run. The PV tail also prepares Q fragments for the next
tile. The kernel reserves 82 KiB of shared memory per CTA.

Guarded softmax tracks saturation and corrects the affected tile. Rows
with non-finite packed FP16 accumulators retry in FP32 on the same stream,
including during graph replay. FP8 operands, probability rounding and
packed accumulation are approximate. The operator tests require relative
output L2 error below 0.065 and check score maxima and LSE with
`atol=0.10, rtol=0.015`.

## Validation and timing

Run the tests and benchmark from a built checkout on M890P.

```bash
python -m pytest -q tests/test_mega_fp8_prefill.py tests/test_mega_fp8.py tests/test_sparse_quantized.py
for n in 4096 8192 16384 32768 65536; do
    python benchmark/bench_mega_fp8_prefill.py --tokens "$n" --out "prefill-$n.json" --peak-tflops 830
done
```

The prefill suite covers FP64 reference statistics, H64/H128, output
layouts, scales, invalid/empty rows, ragged lists, 4096-row chunking,
graph replay and accumulator overflow recovery. CI runs it via
`.github/workflows/scripts/casecmd.list` on supported hardware.
The benchmark checks selected rows against an independent FP64 reference,
then measures the complete eager API, including allocation, Q conversion,
RoPE, output quantization and retries. Input preparation and the reference
are excluded. The benchmark reports the median of seven trials after
eight warmups, with 20 calls per trial. Nominal MFU divides
`4 * tokens * heads * topk * 512` by elapsed seconds and the supplied
dense FP8 peak in FLOP/s.

### Operator measurements

The table reports the median complete eager API time from a separate
paired benchmark of the streaming implementation on one M890P. Each
configuration used 18 rounds of 20 calls, H64, D512, 640 indices per
query, 69,759 KV rows, channel4096 output and an 830 TFLOP/s peak.
All four outputs matched the earlier FP8 implementation byte for byte.
The benchmark also checked five rows per input against an FP64 reference.

| Query tokens | Latency (ms) | Nominal MFU |
| ---: | ---: | ---: |
| 4,096 | 0.901339 | 45.93% |
| 8,192 | 1.772350 | 46.71% |
| 16,384 | 3.514201 | 47.12% |
| 32,768 | 6.999470 | 47.31% |
| 65,536 | 13.988897 | 47.35% |

### Historical model checks

These results predate the streaming optimizations above. The
DeepSeek-V4.1-Flash-1017 model checks used MXFP4 MoE, FP8 dense weights,
eight M890P devices, real expert routing and a frozen SGLang integration.

| Historical model check | Baseline | Candidate |
| --- | ---: | ---: |
| GSM8K numeric answers, 1319 questions | 1275 (repeat: 1277) | 1283 (97.27%) |
| Long-context known answers, 32 requests | 30 | 26 (six empty responses) |
| Prefill step, 124K cached prefix + 16K new input, B4096 | 348.568447 ms | 335.874885 ms |

The long-context regression remains unresolved. Keep native FP8 opt-in and
validate model quality for the intended workload before deployment. GSM8K
alone is insufficient to promote this path as a production default.
