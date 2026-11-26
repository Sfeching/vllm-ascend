# Packed C8 offload data plane: local implementation boundary

This is a prerequisite for the GLM-5.3 v0.30 offload experiment without DCP.
It is not an announcement that packed C8 offload serving is supported.
The config and backend serving guards remain. Runner allocation and reshape
now provide the distinct packed handle with strict per-layer ABI checks;
manager registration and PD metadata can consume it. LIM selection routing,
packed current writes, miss copies and the quant SFA call are now connected
at the Python/CPU-validated boundary. NPU execution is not validated.

## Byte ABI

`PackedC8Layout` in
`vllm_ascend/distributed/kv_transfer/sparse_kv_offload/packed_c8.py`
uses the resident C8 sparse attention ABI:

| Field | Bytes per token |
| :--- | ---: |
| INT8 latent | `latent_dim` |
| BF16 RoPE | `2 * rope_dim` |
| FP32 tile scales | `4 * (latent_dim / tile_size)` |

For latent 512, RoPE 64 and tile 128, the row is 656 bytes:
latent `[0:512]`, RoPE `[512:640]`, scales `[640:656]`.
RoPE and scales are preserved as bytes, not quantized again.
The layout rejects noninteger dimensions, unaligned FP32 fields,
incorrect component dtypes, inconsistent token counts, truncated rows and
noncontiguous backing storage. Typed field views share the packed backing.

Native INT8 `AscendSFAImpl` now creates this immutable layout at initialization
and uses its `pack_byte_components` in `_store_parallel_kv`.
This shares the packing contract with the offload primitives. TQ4 and A5 FP8
continue to use their original packing path.

## Host and hot allocations

`allocate_packed_c8_buffers` returns `PackedC8CacheBuffers`, containing:

- an optional device paged main cache, for colocate debug only;
- one packed host paged cache on TP0;
- one packed hot arena on every rank, including a second private dummy arena.

It is a distinct one-component handle, not the BF16 manager's six-tuple.
The immutable handle carries its per-layer `PackedC8Layout`, including NoPE
layers whose RoPE dimension is zero.
The hot shape is
`[2 * (max_num_seqs + 2), hot_tokens + 2 * 128, 1, row_bytes]`.
The allocator clears the hot backing for capture padding.
It does not multiply the hot cache by the speculative width.

Callbacks isolate allocation from NPU package initialization. The production
host callback must return shared pinned MemFabric memory with 2 MiB alignment;
ordinary aligned CPU memory only supplies a CPU test fixture. Alignment and
byte sizing tests do not verify registration, GVA restoration or pinning.
`NPUModelRunner` now routes packed host-main layers through the factory and
validates their existing handles during reshape. It uses each layer's actual
latent/RoPE dimensions when creating C8 cache specs. Indexer allocation cannot
replace an already allocated main handle or populate a main layer with indexer
storage from a shared descriptor.

The profile reservation uses each layer's actual packed hot shape. The runner
holds those scratch buffers until `profile_run` finishes or raises, then
releases them before allocating the real cache. The host-page memory planner
continues to count packed spec bytes and independent device indexer pages;
its conservative alignment reserve is retained.

SFA composition extracts the handle's hot backing for decode-only offload,
or the device-page backing for debug prefill, then appends the independent
resident indexer and scale operands. NoPE attention keeps a single main
operand. This composition does not translate selection indices or enable a
BF16 fused kernel for C8.

## Row mapping and copies

`translate_paged_rows` translates logical token IDs through the current
device block table. Written tokens on missing or poisoned pages produce a
device fault mask. Prefix lengths beyond table capacity also produce faults.
Padding and unwritten suffix tokens map to `-1`. The caller must turn faults
into request failures before reporting success; silently suppressing a copy
is insufficient. Host block 0 is reserved; hot arena block 0 must be allowed
explicitly. All clamps precede INT64 address multiplication.

`PackedC8CopyWorkspace` owns stable INT64 source/destination, INT32 length and
count buffers. It prepares current-token D2H writeback or arbitrary selected
physical-row copies without dequantization. Invalid slots get an address
inside the backing allocation and zero length. Failed preparation disarms old
descriptors. Overlapping same-device source/destination storage is rejected.
Submission consumes prepared descriptors once and propagates MemFabric errors.

Device preparation and submission must use the same actual NPU stream.
Submission requires that stream explicitly and records device tensor lifetimes
on it. The worker must own shared host allocations until stream completion.
Concurrent streams/layers require separate workspaces. These are integration
requirements, not verified NPU behavior.

## Shared GVA and PD integration

The existing C++ `sparse_kv_restore_int16_tensor` uses CPU `at::from_blob`
without conversion or ownership. `restore_packed_c8_pages` restores the same
byte range through that operator and reinterprets it with `.view(torch.int8)`.
It checks the pointer, 2 MiB alignment, signed address range, page geometry,
and returned dtype/device/pointer/shape/contiguity before returning a view.
No new C++ restore operator is needed. This is source inspection plus CPU
view validation; it is not execution of the compiled Ascend binding.

`SparseKVOffloadManager.register_kv_caches` branches on `PackedC8CacheBuffers`.
It rejects mixed packed/BF16 layers and validates host/hot/debug geometry
before broadcasting per-layer GVA, shape and field dimensions. TP peers
restore one byte view per layer. The manager retains the handles and provides
separate per-layer writeback and selection-copy workspaces. Registration does
not call the BF16 fused attention operators or create a second BF16 cache.

The PD producer identifies the actual attention layer's resident C8 layout.
`LayerMetadata` and `MF_META` carry additive `main_cache_format` and
`main_cache_dims` fields. C8 uses `sfa_c8_v1` and one main component; legacy
peers default to the floating pair. Consumer manager views and hot bases are
passed to the read thread as component tuples. NoPE and RoPE dimensions are
checked separately for each layer.

The reader checks P/D formats, dimensions, component counts and external block
byte strides. It copies one packed main component, with independent indexer
and indexer-scale legs. Full blocks, short dense prompts and circular partial
tails all use the same packed row bytes. Main ownership remains partitioned
over D TP; unequal P/D TP contributors partition the indexer and scale together.
Out-of-range hot slots and oversized tails fail before a transfer is submitted.
The host views remain referenced by the manager and read state.

## Evidence and remaining serving integration

`packed_c8_selection.py` masks causality using original source IDs before
emitting virtual hot indices. Long rows append the visible circular tail;
short rows keep the original LIM selection. Saved MTP reuse extents do not
include later current tokens. The native quant SFA call uses `sparse_mode=0`,
because recycled slot IDs do not represent causal positions.

The offload override of `_store_parallel_kv` packs the native INT8 component
outputs, writes every rank's private current-token hot slots, and writes the
shared host cache on TP0. It does not scatter host slot IDs into hot storage.
Selection copies use only the count-bounded LIM miss union for that layer.
Later MTP reuse never reads stale miss buffers. Cache binding and eager dense
or circular-tail rollback use per-layer packed byte widths, independently of
the BF16 address arrays. All decode copies pass the actual preparation stream
to the persistent workspace.

Mapping faults are device masks. A `torch._assert_async` check rejects the
batch instead of silently treating a failed copy as successful attention.
CPU rejection is tested. NPU assertion support and graph error propagation
are pending; this does not establish per-request failure isolation.

`tests/ut/kv_offload/test_packed_c8_offload_cpu.py` has 64 passing CPU tests.
They execute real CPU `memcpy` through production address descriptors, verify
packing and page mapping, and compare a CPU C8 attention reference before and
after selected rows enter the hot cache. They cover duplicates, partial pages,
padding, poisoned page IDs, descriptor address stability and source aliasing.
An AST-loaded resident writer test executes the production method body.

`test_packed_c8_pd_cpu.py` additionally has 54 CPU tests: raw GVA aliases,
manager owner/peer metadata and per-layer geometry, production producer/consumer
binding and wire fields, real CPU memcpy with distinct block bytes, dense/tail
destinations, four-TP main ownership, unequal-TP indexer/scale ownership and
layout mismatch rejection. Fourteen cases invoke unchanged existing BF16
descriptor regressions with AST-loaded production definitions.
The previous combined local adaptation suite had 223 passing tests.

`test_packed_c8_runner_cpu.py` adds 48 CPU cases executing production runner
allocation/reshape/spec/composition methods, actual CPU allocations and views,
packed host/device memory planning, profile reservation lifetime, existing
BF16 composition/profile dispatch and the retained config/backend rejections.
The runner milestone had 271 passing tests. The new
`test_packed_c8_selection_cpu.py` adds 34 cases for original-token causality,
miss-only real byte copies, production attention/manager dispatch, TP0 host
ownership, MTP saved extents, variable request widths, inactive padding,
circular-tail rotation, NoPE/RoPE numerical reference equality and rollback.
The complete local suite now has 305 passing tests.

This is neither a CANN build nor execution of the NPU C8 attention operator.
Runner storage, manager registration, composition and PD components are
implemented at the Python/CPU-verified boundary. Full integration still requires:

1. Actual C8 prolog and quant SFA execution through complete NoPE/indexer-sharing
   and MTP paths, including first/steady selections and rollback. The CPU reference
   is not an NPU kernel test, and the 2048-plus-tail sparse extent must be tested
   against the deployed CANN binary.
2. NPU registration, actual raw-GVA restore, descriptor execution, complete PD
   source-capacity/terminal/lease checks and indexer ownership under PP/MTP.
3. Capture/replay, peer readiness, host ownership, cancellation, request reuse,
   wake/reload, assertion error propagation and numerical tests on the actual NPU stack.
4. Four-node service, official AISBench, separate profiling and GPQA.

Do not remove the serving guards based on CPU tests alone.
