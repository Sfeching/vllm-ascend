# GLM-5.3 BF16 Pooled PD Deployment

Repository: <https://github.com/Sfeching/vllm-ascend>

Base commit: `df380d22f8f7d0b220b037cda6e255fd1b67bc02` on
`glm53_kv_offloading`. The passive-consumer fix, tests and this guide are
delivered as a follow-up commit on this branch and as offline patches relative
to the base commit.

## Validated Configuration

The 2026-11-27 deployment used four A3 hosts (64 dies). Prefill occupied two
hosts with TP16/PP2/DCP16, resident main KV and MTP1. Decode occupied two hosts
with DP8/TP4/PP1/DCP1, BF16 sparse host offload, fused overlap and MTP3.
Both roles explicitly used `--kv-cache-dtype bfloat16`; INT8 applied only to
`--attention_config.indexer_kv_dtype int8`. The context limit was 524288.

Four standalone MemCache providers each contributed 48 GiB, for a 192 GiB
Prefill prefix pool. Engine-local MemCache DRAM was `0GB`. Each Decode host
reserved four separate 110 GiB sparse host pools plus 48 GiB shared capacity
(488 GiB before system and runtime overhead). These allocations are independent.

Both roles used `MultiConnector`. Prefill's AscendStore entry was `kv_producer`,
with `use_layerwise=false`. Decode retained `SfaRemoteD2HConnector` for
layerwise KV reception, alongside this passive entry:

```json
{
  "kv_connector": "AscendStoreConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "backend": "memcache",
    "use_layerwise": false,
    "consumer_is_to_load": false,
    "consumer_is_to_put": false
  }
}
```

This is a connector entry, not the complete launch configuration. Set
node-specific lookup ports and matching MemCache config paths in the full
deployment template. Preserve the SfaRemoteD2H CP metadata and native runtime
dependencies described in the
[offloading design](Design_Documents/layerwise_and_sparse_kv_cache_offloading.md).

## Passive Consumer Compatibility

Sparse offload registration supplies composite buffers that can contain
`None`. A passive pool consumer neither reads nor writes these buffers.
`KVPoolWorker.register_kv_caches` therefore returns before inspecting caches
for a non-layerwise passive consumer. Producer, load-enabled, put-enabled and
layerwise registrations retain their existing behavior.

The initialization guard rejects direct AscendStore load/put when sparse
Decode offload is enabled. Shared capacity on a Decode host comes from the
standalone provider; Decode still receives BF16 main KV through
SfaRemoteD2H and writes it into its own sparse host pool.

The CPU regression extracts the actual worker methods without loading NPU
libraries. Its 13 cases cover passive registration on four TP ranks, active
role behavior, early rejection and request completion without pool buffers.

```bash
python3 -m pytest --noconftest \
  tests/ut/kv_offload/test_ascend_store_passive_consumer_cpu.py
```

For a standalone copy of the test, `ASCENDSTORE_WORKER_SOURCE` selects the
worker source file. This is a test-only override, not a serving parameter.

## Validation Results and Limits

Functional validation completed 35/35 requests across all eight Decode DPs.
After resetting Prefill's local cache, repeated requests loaded 32768 and
471040 tokens from the external pool. A 48-object placement sample found
26 Prefill objects on the two Decode providers.

The official AISBench revision was
`5205238fbaaff7dfb1894c5f7745cc1eae00529b` (3.1.0). Formal performance used
471040 input / 1024 output tokens, nominal 90% shared prefixes, per-level
warmup, five requests per concurrency unit and no profiler in timed windows.

| Concurrency | Successful | Output tok/s | Mean TTFT (s) | Mean TPOT (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5/5 | 34.724 | 6.354 | 22.608 |
| 2 | 10/10 | 65.530 | 7.039 | 23.147 |
| 4 | 20/20 | 120.349 | 7.848 | 23.989 |
| 8 | 40/40 | 204.555 | 11.817 | 24.905 |
| 16 | 80/80 | 249.108 | 35.063 | 25.175 |

Across 155 successful requests, external reads supplied 317440 tokens
(0.435% of Prefill input), with 4960 GET calls and 4960 keys. Each request
loaded 2048 external tokens; local cache covered 89.565% of input. This proves
pool reads occurred but does not show a consistent throughput gain.
Historical non-pooled runs had different cache states and are not a controlled
pooling A/B.

GPQA Diamond completed 198/198 requests, with 182 correct (91.92%). Three
requests hit the 102400-token output limit without an extracted answer and
were scored incorrect. This was one zero-shot CoT sample at temperature 1.0,
top-p 0.95 and concurrency 16. GPQA external pool hits were zero; it validates
this serving configuration's accuracy, not external-prefix reuse accuracy.

Production capacity, long-term stability and the previously observed D0
reconnection diagnostic remain outside this acceptance. The retained
2026-11-26 Decode profiling is historical and is not profiling of this pooled
performance run.
