# FSA framework port from v0.26 to v0.30

This port adapts the framework changes from private commit
`42729a81635359018635e032a7e85085667256ef` (the incremental PR17031
implementation) to v0.30's `SparseKVOffloadManager` and ACL graph wrapper.
It also carries the PR17015 LRU thread budget.

The changes apply to the optional BF16 fused-overlap path. They do not enable
main-cache INT8 offloading: the configuration, allocation and attention guards
remain in place until that data path is implemented and validated.

## Controls

All environment controls are defined in `vllm_ascend/envs.py`. They are
non-sensitive, accept only `0` or `1`, and are read at their documented scope.

| Control | Default | Behavior |
| :--- | :---: | :--- |
| `VLLM_ASCEND_FSA_ASYNC_PLAN` | 1 | Use the planner side stream for eager execution. Graph execution continues to use that stream even when this setting is 0. |
| `VLLM_ASCEND_FSA_REUSE_WRITEBACK_LAYOUT` | 1 | Reuse slot offsets within one actual graph capture and one stream. Only applies when the fused descriptor builder is disabled. |
| `VLLM_ASCEND_FSA_FUSED_WRITEBACK_DESCRIPTORS` | 1 | Generate current-token BF16 writeback descriptors in one Triton kernel. MemFabric still performs the copy and its failure is propagated. |
| `VLLM_ASCEND_FSA_PAIRED_CURRENT_SCATTER` | 1 | Scatter current BF16 K/Rope together. Unsupported tensor layouts fall back to the native two-scatter implementation. |
| `VLLM_ASCEND_FSA_VALIDATE_DEVICE_METADATA` | 1 | Preserve v0.30's device-value checks. Disable only in a separately validated experiment; structural checks remain enabled. |

The metadata validation default intentionally differs from the v0.26 reference
(which defaults to 0). The initial v0.30 adaptation retains the existing
correctness checks until an NPU experiment validates their removal.

`sparse_kv_offload_config.lru_max_threads` defaults to 8 and is limited by the
worker's CPU affinity. It is not limited by request count because MTP can
produce multiple token rows per request.

## Capture and stream dependencies

The graph wrapper creates a unique `ascend_graph_capture_token` under its
existing `ExitStack`. The token is removed, or a previous token restored, after
capture succeeds or fails. It is not a persistent forward-context flag.

Unfused writeback offset reuse requires that token to match the manager's
current capture. Its key includes slot tensor identity, host token capacity,
K/Rope row byte sizes, device and stream. Host pool bases are added separately
for each layer. A new capture clears the cache; eager execution and an absent
token compute current offsets without reusing cached values.

The fused descriptor path always regenerates descriptors and does not use this
layout cache. Its wrapper checks all descriptor capacities, count shape,
tensor contiguity/dtypes and KV row byte strides before launch. Negative and
out-of-range slots receive zero copy lengths. Address arithmetic is INT64.

Planner inputs are copied on the planner stream. Eager asynchronous inputs are
recorded on that stream to preserve their allocator lifetime. Copying an owner
plan into another CPU membership buffer waits for the owner plan to finish.
Graph planning on TP0 joins the KV writer before publishing readiness; reused
layers publish readiness before peer selection reads. The original final
writeback join is retained.

## PD request retry boundary

The layerwise proxy retries P notification and D stream POSTs only for
connection establishment errors (`ConnectError` or `ConnectTimeout`).
HTTP status errors, read/write failures and protocol errors may follow backend
admission or KV side effects and are propagated without another POST.

For D, receiving response headers already establishes the no-retry boundary;
the arrival of the first text chunk is not required. A later connection-class
exception during stream iteration is also propagated. Cancellation closes the
response, and a stream failure is not converted to successful exhaustion.

## Validation scope

The focused CPU suite checks actual configuration/coroutine/method bodies with
real HTTPX handling and CPU tensors. It simulates NPU streams, compiled planner
entry points and MemFabric copies without importing or installing torch_npu.
A CPU interpreter of the descriptor kernel body verifies its arithmetic and
masked stores across tile boundaries and offsets exceeding 2 GiB.

These checks do not compile Triton or AscendC, prove NPU stream ordering,
validate graph replay or sleep/wake behavior, or demonstrate SFA numerical
correctness or end-to-end performance. Before deployment, validate the actual
four-node source/so identity, build with the matching Ascend stack, and run
the numerical, boundary, graph, service and benchmark gates.
