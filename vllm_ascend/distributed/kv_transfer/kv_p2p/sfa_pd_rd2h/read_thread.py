# SPDX-License-Identifier: Apache-2.0
"""D-side memfabric pull read thread for SFA PD RD2H."""

from __future__ import annotations

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.cp_transfer import reconstruct_rows

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import msgspec
import numpy as np
import zmq
from vllm.logger import logger
from vllm.utils.network_utils import get_ip

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import (
    DSparkContextDescriptor,
    DSparkContextReceiver,
    DSparkContextSubmission,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_kv import (
    DraftKVCacheMetadata,
    build_draft_kv_read_batches,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import (
    DSPARK_DRAFT_KV,
    DSPARK_DRAFT_KV_ACK,
    MF_META,
    MF_META_ACK,
    READ_DONE,
    READ_FAILED,
    READ_READY_BATCH,
    SFAPD_PROTOCOL_VERSION,
    CopySfaTailDest,
    DSparkDraftKVStatus,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.packed_c8 import PackedC8Layout

READ_THREAD_POLL_TIMEOUT_MS = 100
THREAD_SHUTDOWN_TIMEOUT_SECONDS = 5.0
DEST_BLOCK_WAIT_TIMEOUT = 2.0
DEST_BLOCK_WAIT_INTERVAL = 0.001


@dataclass
class ConsumerReadState:
    num_blocks: int
    tp_size: int
    layer_metadata: dict[str, Any]
    main_name_to_idx: dict[str, int]
    cpu_pools: list[tuple[Any, ...] | None]
    main_gva_bases: list[tuple[int, ...]]
    main_block_lens: list[tuple[int, ...]]
    indexer_tensors: list[Any | None]
    indexer_scale_tensors: list[Any | None]
    dest_blocks_by_req: dict[str, tuple[list[int], list[int]]]
    get_offload_layer_id: Callable[[str], int]
    main_cache_format: str = "bf16_pair"
    main_cache_dims: tuple[int, ...] = ()
    main_cache_dims_by_layer: dict[str, tuple[int, ...]] = field(default_factory=dict)
    topk_main_bases: list[tuple[int, ...]] = field(default_factory=list)
    topk_num_rows: int = 0
    copy_sfa_tail_by_req: dict[str, CopySfaTailDest] = field(default_factory=dict)
    topk_k_bases: list[int] = field(default_factory=list)
    topk_v_bases: list[int] = field(default_factory=list)
    topk_row_tokens: int = 0
    topk_hot_tokens: int = 0
    block_size: int = 128
    dspark_context_receiver: DSparkContextReceiver | None = None
    dspark_draft_kv_metadata: dict[str, DraftKVCacheMetadata] = field(default_factory=dict)
    dspark_draft_blocks_by_req: dict[str, dict[int, tuple[int, ...]]] = field(default_factory=dict)


def _coalesce_desc(
    peer: np.ndarray,
    local: np.ndarray,
    length: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = peer.shape[0]
    if n <= 1:
        return peer, local, length
    contiguous = (peer[1:] == peer[:-1] + length[:-1]) & (local[1:] == local[:-1] + length[:-1])
    if contiguous.all():
        return peer[:1], local[:1], np.array([int(length.sum())], dtype=np.int64)
    run_start = np.concatenate(([0], np.nonzero(~contiguous)[0] + 1))
    run_end: np.ndarray = np.append(run_start[1:] - 1, n - 1)
    cum = np.cumsum(length)
    merged_len = cum[run_end] - cum[run_start] + length[run_start]
    return peer[run_start], local[run_start], merged_len


def _tp_block_range(
    num_blocks: int,
    tp_rank: int,
    tp_size: int,
    start_block: int = 0,
) -> tuple[int, int]:
    # Rotate the first owner by the chunk's global start so consecutive small
    # chunks do not all fall on TP0.
    logical_rank = (tp_rank - start_block % tp_size) % tp_size
    blocks_per_rank, remainder = divmod(num_blocks, tp_size)
    start = logical_rank * blocks_per_rank + min(logical_rank, remainder)
    count = blocks_per_rank + int(logical_rank < remainder)
    return start, start + count


class MembPullReadThread(threading.Thread):
    """D-side thread for memfabric pull.

    Receives READ_READY_BATCH from P, reads KV from P's HBM via
    batch_transfer_sync_read, then replies with READ_DONE or READ_FAILED.
    """

    def __init__(
        self,
        tp_rank: int,
        side_channel_port: int,
        engine: Any,
        state: ConsumerReadState,
    ):
        super().__init__(daemon=True, name=f"MembPullReadThread-TP{tp_rank}")
        self.tp_rank = tp_rank
        self.side_channel_port = side_channel_port
        self.engine = engine
        self._state = state
        self.ready_event = threading.Event()
        self._p_session: str | None = None
        self._p_layer_meta: dict[str, Any] = {}
        self._p_sessions: dict[bytes, str] = {}
        self._p_layer_metas: dict[bytes, dict[str, Any]] = {}
        self._p_pp_topology: dict[bytes, tuple[int, int]] = {}
        self._done_requests: set[str] = set()
        self._failed_requests: set[str] = set()
        # Request completion needs every flattened PP/TP contributor.
        self._done_contributors: dict[str, set[int]] = {}
        self._expected_ratio: dict[str, int] = {}
        self._lock = threading.Lock()
        self._host = get_ip()
        self._stop_event = threading.Event()
        self.startup_error: BaseException | None = None

    def bind_dspark_context_receiver(self, receiver: DSparkContextReceiver) -> None:
        self._state.dspark_context_receiver = receiver

    def _record_chunk_done(self, done_ext_ids: list[str], group_member_idx: int, ratio: int) -> None:
        """Accumulate a contributor's last-layer arrival."""
        with self._lock:
            for ext_id in done_ext_ids:
                previous = self._expected_ratio.setdefault(ext_id, ratio)
                if previous != ratio:
                    self._failed_requests.add(ext_id)
                    continue
                contributors = self._done_contributors.setdefault(ext_id, set())
                contributors.add(group_member_idx)
                if len(contributors) >= ratio:
                    self._done_requests.add(ext_id)
                    self._done_contributors.pop(ext_id, None)
                    self._expected_ratio.pop(ext_id, None)

    def discard_requests(self, ext_ids: set[str]) -> None:
        """Drop partial contributor state for finished/cancelled requests."""
        with self._lock:
            for ext_id in ext_ids:
                self._done_contributors.pop(ext_id, None)
                self._expected_ratio.pop(ext_id, None)

    def get_and_clear_done(self) -> set[str]:
        with self._lock:
            d = self._done_requests
            self._done_requests = set()
            return d

    def get_and_clear_failed(self) -> set[str]:
        with self._lock:
            failed = self._failed_requests
            self._failed_requests = set()
            return failed

    def run(self):
        from vllm.utils.network_utils import make_zmq_path, make_zmq_socket

        handshake_port = self.side_channel_port + self.tp_rank
        path = make_zmq_path("tcp", self._host, handshake_port)
        logger.info("MembPull read thread listening on: %s", path)
        ctx = zmq.Context()  # type: ignore[attr-defined]
        sock = None
        try:
            try:
                sock = make_zmq_socket(
                    ctx=ctx,
                    path=path,
                    socket_type=zmq.ROUTER,  # type: ignore[attr-defined]
                    bind=True,
                )
                sock.setsockopt(
                    zmq.RCVTIMEO,  # type: ignore[attr-defined]
                    READ_THREAD_POLL_TIMEOUT_MS,
                )
            except BaseException as error:
                self.startup_error = error
                logger.error("MembPull read thread failed to start on %s: %s", path, error)
                return
            finally:
                self.ready_event.set()
            decoder = msgspec.msgpack.Decoder(type=tuple)
            encoder = msgspec.msgpack.Encoder()
            while not self._stop_event.is_set():
                try:
                    frames = sock.recv_multipart()
                    if len(frames) < 2:
                        continue
                    identity = frames[0]
                    payload = [f for f in frames[1:] if f != b""]
                    if len(payload) != 1:
                        continue
                    msg = decoder.decode(payload[0])
                    msg_type = msg[0]

                    if msg_type == MF_META:
                        if len(msg) not in (3, 6):
                            raise ValueError(f"MF_META must contain 3 or 6 fields, got {len(msg)}")
                        p_session = msg[1]
                        if not isinstance(p_session, str):
                            raise ValueError("MF_META session must be a string")
                        p_layer_meta = msgspec.msgpack.decode(msg[2])
                        unknown_layers = set(p_layer_meta) - set(self._state.layer_metadata)
                        if unknown_layers:
                            raise ValueError(f"MF_META contains layers unknown to D: {sorted(unknown_layers)}")
                        if len(msg) == 3:
                            pp_rank, pp_size = 0, 1
                        else:
                            version, pp_rank, pp_size = map(int, msg[3:6])
                            if version != SFAPD_PROTOCOL_VERSION:
                                raise ValueError(
                                    f"SFAPD protocol version mismatch: P={version}, D={SFAPD_PROTOCOL_VERSION}"
                                )
                            if pp_size < 1 or not 0 <= pp_rank < pp_size:
                                raise ValueError(f"invalid producer PP topology: rank={pp_rank}, size={pp_size}")
                        self._p_session = p_session
                        self._p_layer_meta = p_layer_meta
                        self._p_sessions[identity] = p_session
                        self._p_layer_metas[identity] = p_layer_meta
                        self._p_pp_topology[identity] = (pp_rank, pp_size)
                        logger.info(
                            "Received MF_META: P session=%s, %d layers", self._p_session, len(self._p_layer_meta)
                        )
                        if logger.isEnabledFor(logging.DEBUG):
                            for layer_name, layer_meta in self._p_layer_meta.items():
                                logger.debug(
                                    "MembPull D recv MF_META layer=%s: base_addrs=%s, "
                                    "block_len=%s, block_size_scale=%s",
                                    layer_name,
                                    layer_meta.get("base_addrs"),
                                    layer_meta.get("block_len"),
                                    layer_meta.get("block_size_scale"),
                                )
                        if len(msg) == 3:
                            sock.send_multipart((identity, b"", b"ACK"))
                        else:
                            sock.send_multipart((identity, b"", encoder.encode((MF_META_ACK, SFAPD_PROTOCOL_VERSION))))

                    elif msg_type == DSPARK_DRAFT_KV:
                        self._handle_dspark_draft_kv(identity, msg, sock, encoder)

                    elif msg_type == READ_READY_BATCH:
                        layer_idx = msg[1]
                        layer_name = msg[2]
                        # Normalize each request to:
                        # (external_req_id, p_main_block_ids,
                        #  p_indexer_block_ids, main_start_block,
                        #  indexer_start_block). The block-id lists identify
                        # source blocks in P's HBM; the start offsets identify
                        # the first corresponding destination block on D.
                        # Legacy two-field entries contain one shared block-id
                        # list, so use it for both components and default both
                        # destination offsets to zero.
                        read_reqs = [
                            (
                                entry[0],
                                list(entry[1]),
                                list(entry[2] if len(entry) > 2 else entry[1]),
                                int(entry[3]) if len(entry) > 3 else 0,
                                int(entry[4]) if len(entry) > 4 else 0,
                                int(entry[5]) if len(entry) > 5 else None,
                            )
                            for entry in msg[3]
                        ]
                        done_ext_ids = list(msg[4]) if len(msg) > 4 else []
                        # Contributor identity (unequal P/D TP). Absent = legacy single
                        # contributor: member 0 of a 1-member group pulls everything.
                        group_member_idx = int(msg[5]) if len(msg) > 5 else 0
                        ratio = max(int(msg[6]), 1) if len(msg) > 6 else 1
                        logger.debug(
                            "MembPull D recv READ_READY_BATCH: layer=%d (%s), reqs=%d, done_reqs=%d",
                            layer_idx,
                            layer_name,
                            len(read_reqs),
                            len(done_ext_ids),
                        )
                        succeeded = False
                        try:
                            p_session = self._p_sessions.get(identity)
                            p_layer_meta = self._p_layer_metas.get(identity)
                            if p_session is None or p_layer_meta is None:
                                raise RuntimeError(
                                    "MF_META was not received from this P connection before READ_READY_BATCH"
                                )
                            if read_reqs:
                                self._do_read_batch(
                                    layer_name,
                                    read_reqs,
                                    p_session=p_session,
                                    p_layer_meta=p_layer_meta,
                                    group_member_idx=group_member_idx,
                                    ratio=ratio,
                                )
                            sock.send_multipart((identity, b"", encoder.encode((READ_DONE, layer_idx))))
                            succeeded = True
                            logger.debug(
                                "MembPull D sent READ_DONE: layer=%d (%s), reqs=%d, done_reqs=%d",
                                layer_idx,
                                layer_name,
                                len(read_reqs),
                                len(done_ext_ids),
                            )
                        except Exception as e:
                            logger.error(
                                "MembPull batch read failed for layer %d (%s), reqs=%d: %s",
                                layer_idx,
                                layer_name,
                                len(read_reqs),
                                e,
                            )
                            failure_payload = encoder.encode((READ_FAILED, layer_idx, str(e)))
                            sock.send_multipart((identity, b"", failure_payload))
                            failed_ids = {entry[0] for entry in read_reqs}
                            failed_ids.update(done_ext_ids)
                            with self._lock:
                                self._failed_requests.update(failed_ids)
                        if succeeded and done_ext_ids:
                            pp_rank, pp_size = self._p_pp_topology[identity]
                            self._record_chunk_done(
                                done_ext_ids,
                                pp_rank * ratio + group_member_idx,
                                pp_size * ratio,
                            )

                    else:
                        logger.error("MembPull got unexpected message %s", msg)
                except zmq.Again:  # type: ignore[attr-defined]
                    continue
                except Exception as e:
                    logger.error("MembPull exception: %s: %s", type(e), e)
        finally:
            self.ready_event.set()
            if sock is not None:
                sock.close(linger=0)
            ctx.destroy(linger=0)

    def _handle_dspark_draft_kv(self, identity, msg, sock, encoder) -> None:
        """Pull P-computed draft cache pages directly into D's resident pages."""
        request_id = generation = ""
        receiver = self._state.dspark_context_receiver
        descriptor = None
        reserved = False
        status = DSparkDraftKVStatus.FAILED
        try:
            if len(msg) != 8:
                raise ValueError(f"DSpark draft-KV message must contain 7 fields, got {len(msg) - 1}")
            (
                _,
                request_id,
                generation,
                prompt_tokens,
                aux_layer_ids,
                hidden_size,
                remote_metadata,
                source_blocks_by_group,
            ) = msg
            request_id = str(request_id)
            generation = str(generation)
            descriptor = DSparkContextDescriptor(
                request_id=request_id,
                generation=generation,
                prompt_tokens=int(prompt_tokens),
                aux_layer_ids=tuple(int(layer_id) for layer_id in aux_layer_ids),
                hidden_size=int(hidden_size),
            )
            p_session = self._p_sessions.get(identity)
            if p_session is None:
                raise RuntimeError("DSpark draft KV arrived before this P connection completed MF_META")
            pp_rank, pp_size = self._p_pp_topology[identity]
            if pp_rank != pp_size - 1:
                raise RuntimeError("DSpark draft KV must come from the final Prefill PP stage")
            if receiver is None:
                status = DSparkDraftKVStatus.BACKPRESSURE
            else:
                admission, reserved = receiver.begin_direct_transfer(descriptor)
                if admission is DSparkContextSubmission.BACKPRESSURE:
                    status = DSparkDraftKVStatus.BACKPRESSURE
                elif admission is DSparkContextSubmission.STALE:
                    status = DSparkDraftKVStatus.STALE
                elif not reserved:
                    # A previous acknowledgement may have been lost; the full
                    # copy already completed, so the retry is safe to accept.
                    status = DSparkDraftKVStatus.ACCEPTED
                else:
                    remote = self._decode_draft_kv_metadata(remote_metadata)
                    local = self._state.dspark_draft_kv_metadata
                    if not local or set(remote) != set(local):
                        raise ValueError("P/D DSpark draft KV layer names do not match")
                    source_by_group = {
                        int(group): tuple(map(int, blocks)) for group, blocks in source_blocks_by_group.items()
                    }
                    dest_by_group = self._state.dspark_draft_blocks_by_req.get(request_id)
                    if dest_by_group is None:
                        raise RuntimeError("D draft block table was missing after DSpark admission")
                    expected_source_groups = {item.group_id for item in remote.values()}
                    expected_dest_groups = {item.group_id for item in local.values()}
                    if set(source_by_group) != expected_source_groups:
                        raise ValueError("P DSpark draft block tables do not cover its source cache groups")
                    if set(dest_by_group) != expected_dest_groups:
                        raise ValueError("D DSpark draft block tables do not cover its destination cache groups")
                    source_by_layer = {name: source_by_group[item.group_id] for name, item in remote.items()}
                    for peer_ptrs, local_ptrs, lengths in build_draft_kv_read_batches(
                        remote,
                        local,
                        source_by_layer,
                        dest_by_group,
                        descriptor.prompt_tokens,
                    ):
                        ret = self.engine.batch_transfer_sync_read(
                            p_session,
                            local_ptrs,
                            peer_ptrs,
                            lengths,
                        )
                        if ret != 0:
                            raise RuntimeError(f"MemFabric DSpark draft KV read failed, ret={ret}")
                    receiver.finish_direct_transfer(descriptor, success=True)
                    reserved = False
                    status = DSparkDraftKVStatus.ACCEPTED
        except Exception as error:
            status = DSparkDraftKVStatus.FAILED
            if descriptor is not None and reserved and receiver is not None:
                try:
                    receiver.finish_direct_transfer(descriptor, success=False)
                except Exception:
                    logger.exception("Could not quarantine failed DSpark draft KV allocation")
            if request_id:
                with self._lock:
                    self._failed_requests.add(request_id)
            logger.error(
                "MembPull DSpark draft KV read failed: req=%s generation=%s: %s",
                request_id,
                generation,
                error,
            )
        if request_id and generation:
            sock.send_multipart(
                (
                    identity,
                    b"",
                    encoder.encode((DSPARK_DRAFT_KV_ACK, request_id, generation, status.value)),
                )
            )

    @staticmethod
    def _decode_draft_kv_metadata(raw: Any) -> dict[str, DraftKVCacheMetadata]:
        if not isinstance(raw, dict) or not raw:
            raise ValueError("P did not provide DSpark draft KV component metadata")
        result = {}
        required = {
            "group_id",
            "block_size",
            "num_blocks",
            "base_addrs",
            "block_strides",
            "block_lens",
            "block_scales",
            "shapes",
            "dtypes",
        }
        for name, fields in raw.items():
            if not isinstance(name, str) or not isinstance(fields, dict) or set(fields) != required:
                raise ValueError("P DSpark draft KV component metadata has an invalid schema")
            result[name] = DraftKVCacheMetadata(
                group_id=int(fields["group_id"]),
                block_size=int(fields["block_size"]),
                num_blocks=int(fields["num_blocks"]),
                base_addrs=tuple(map(int, fields["base_addrs"])),
                block_strides=tuple(map(int, fields["block_strides"])),
                block_lens=tuple(map(int, fields["block_lens"])),
                block_scales=tuple(map(int, fields["block_scales"])),
                shapes=tuple(tuple(map(int, shape)) for shape in fields["shapes"]),
                dtypes=tuple(map(str, fields["dtypes"])),
            )
        return result

    def stop(self, timeout: float = THREAD_SHUTDOWN_TIMEOUT_SECONDS) -> None:
        self._stop_event.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=timeout)
        if self.is_alive():
            logger.warning("MembPull read thread did not stop within %.1f seconds", timeout)

    def _resolve_read_layer(
        self,
        layer_name: str,
        p_layer_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        state = self._state
        if p_layer_meta is None:
            p_layer_meta = self._p_layer_meta
        pool_idx = state.main_name_to_idx.get(layer_name)
        if pool_idx is None:
            logger.warning("MembPull _do_read: layer %s not in main names, skip", layer_name)
            return None
        offload_id = state.get_offload_layer_id(layer_name)
        if pool_idx != offload_id:
            logger.debug(
                "MembPull _do_read: layer-order mismatch for %s -- pull _main_names "
                "idx=%d != resident offload_id=%d. Using offload_id.",
                layer_name,
                pool_idx,
                offload_id,
            )
        p_meta = p_layer_meta.get(layer_name)
        if p_meta is None:
            logger.warning(
                "MembPull _do_read: layer %s not in P layer_meta (MF_META not received? have %d layers), skip",
                layer_name,
                len(p_layer_meta),
            )
            return None
        p_base_addrs = p_meta["base_addrs"]
        p_block_len = p_meta["block_len"]
        p_block_size_scale = p_meta.get("block_size_scale", [1] * len(p_base_addrs))
        cp_size = p_meta.get("source_cp_size", 1)
        cp_rank = p_meta.get("source_cp_rank", 0)
        cp_interleave = p_meta.get("cp_interleave_tokens", 128)
        cp_block_tokens = p_meta.get("source_block_tokens")
        if type(cp_size) is not int or cp_size < 1:
            raise ValueError("Invalid source CP size")
        if cp_size > 1:
            if (type(cp_size) is not int or type(cp_rank) is not int
                    or not 0 <= cp_rank < cp_size
                    or not isinstance(cp_block_tokens, (tuple, list))
                    or len(cp_block_tokens) != len(p_base_addrs)
                    or any(type(n) is not int or n <= 0 for n in cp_block_tokens)
                    or type(cp_interleave) is not int or cp_interleave <= 0):
                raise ValueError("Invalid source CP geometry")
        main_tensor_count = p_meta.get("main_tensor_count", 2)
        cache_format = p_meta.get("main_cache_format", "bf16_pair")
        cache_dims = tuple(p_meta.get("main_cache_dims", ()))
        d_cache_dims = state.main_cache_dims_by_layer.get(layer_name, state.main_cache_dims)
        expected_count = 1 if state.main_cache_format == "sfa_c8_v1" else 2
        if (
            cache_format != state.main_cache_format or cache_dims != d_cache_dims
            or cache_format not in ("bf16_pair", "sfa_c8_v1")
            or type(main_tensor_count) is not int or main_tensor_count != expected_count
            or len(p_base_addrs) < main_tensor_count
            or len(p_block_len) != len(p_base_addrs) or len(p_block_size_scale) != len(p_base_addrs)
        ):
            raise RuntimeError(
                f"MembPull main cache layout mismatch for {layer_name}: "
                f"P={cache_format}/{cache_dims}/{main_tensor_count}, "
                f"D={state.main_cache_format}/{d_cache_dims}/{expected_count}"
            )
        if any(type(value) is not int or value <= 0 for value in (*p_base_addrs, *p_block_len, *p_block_size_scale)):
            raise RuntimeError(f"MembPull invalid component address or byte stride for {layer_name}")
        capacities = p_meta.get("component_capacity_bytes")
        source_block_capacities = None
        if cache_format == "sfa_c8_v1" or capacities:
            if not isinstance(capacities, (list, tuple)) or len(capacities) != len(p_base_addrs):
                raise RuntimeError(f"MembPull missing or incomplete component capacity for {layer_name}")
            address_limit = (1 << 63) - 1
            external_strides = tuple(size * scale for size, scale in zip(p_block_len, p_block_size_scale))
            for base, capacity, stride in zip(p_base_addrs, capacities, external_strides):
                if (
                    type(capacity) is not int or capacity <= 0 or capacity % stride
                    or base > address_limit - capacity
                ):
                    raise RuntimeError(f"MembPull invalid component capacity or address range for {layer_name}")
            source_block_capacities = tuple(size // stride for size, stride in zip(capacities, external_strides))
        p_has_indexer = bool(p_meta.get("has_indexer", len(p_base_addrs) > main_tensor_count))

        try:
            cpu_ptrs = state.main_gva_bases[offload_id]
            d_lens = state.main_block_lens[offload_id]
        except IndexError as error:
            raise RuntimeError(f"MembPull shared CPU pool metadata is missing for {layer_name}") from error
        p_lens = tuple(p_block_len[i] * p_block_size_scale[i] for i in range(main_tensor_count))
        if len(cpu_ptrs) != main_tensor_count or p_lens != tuple(d_lens):
            raise RuntimeError(
                f"MembPull main KV layout mismatch for {layer_name}: P={p_lens}, D={d_lens}"
            )
        if cache_format == "sfa_c8_v1":
            try:
                layout = PackedC8Layout(*cache_dims)
            except (ValueError, TypeError) as error:
                raise RuntimeError(f"MembPull invalid packed C8 dimensions for {layer_name}") from error
            if p_lens != (state.block_size * layout.row_bytes,):
                raise RuntimeError(f"MembPull packed C8 block stride disagrees with field dimensions for {layer_name}")
        d_indexer = state.indexer_tensors[pool_idx]
        if p_has_indexer != (d_indexer is not None):
            raise RuntimeError(
                f"MembPull indexer presence mismatch for {layer_name}: P={p_has_indexer}, D={d_indexer is not None}"
            )
        indexer = None
        if p_has_indexer:
            assert d_indexer is not None
            indexer_pos = main_tensor_count
            if len(p_base_addrs) <= indexer_pos:
                raise RuntimeError(
                    f"MembPull P metadata for {layer_name} marks an indexer but does not expose its tensor"
                )
            p_dsa_len = p_block_len[indexer_pos] * p_block_size_scale[indexer_pos]
            d_dsa_row_len = d_indexer.element_size() * math.prod(d_indexer.shape[1:])
            d_dsa_len = d_dsa_row_len * (d_indexer.shape[0] // state.num_blocks)
            if p_dsa_len != d_dsa_len * cp_size:
                raise RuntimeError(
                    f"MembPull indexer layout mismatch for {layer_name}: "
                    f"P external block bytes={p_dsa_len}, D={d_dsa_len}"
                )
            indexer = {
                "p_dsa_base": p_base_addrs[indexer_pos],
                "block_len": d_dsa_len,
                "d_base": d_indexer.data_ptr(),
                "shape": tuple(d_indexer.shape),
                "source_block_len": p_dsa_len,
            }

        scale = None
        scale_tensor = state.indexer_scale_tensors[pool_idx] if pool_idx < len(state.indexer_scale_tensors) else None
        scale_pos = main_tensor_count + 1
        p_has_scale = len(p_base_addrs) > scale_pos
        d_has_scale = scale_tensor is not None
        if p_has_scale != d_has_scale:
            raise RuntimeError(
                f"MembPull indexer scale presence mismatch for {layer_name}: P={p_has_scale}, D={d_has_scale}"
            )
        expected_components = main_tensor_count + int(p_has_indexer) + int(d_has_scale)
        if len(p_base_addrs) > expected_components or (d_has_scale and not p_has_indexer):
            raise RuntimeError(f"MembPull unexpected extra cache component for {layer_name}")

        if scale_tensor is not None:
            if len(p_base_addrs) <= scale_pos:
                scale = {"error": "p_addr_mismatch", "p_n": len(p_base_addrs)}
            else:
                p_scale_len = p_block_len[scale_pos] * p_block_size_scale[scale_pos]
                d_scale_row_len = scale_tensor.element_size() * math.prod(scale_tensor.shape[1:])
                d_scale_factor = scale_tensor.shape[0] // state.num_blocks
                d_scale_len = d_scale_row_len * d_scale_factor
                if p_scale_len != d_scale_len * cp_size:
                    scale = {
                        "error": "layout_mismatch",
                        "p_scale_len": p_scale_len,
                        "d_scale_len": d_scale_len,
                    }
                else:
                    scale = {
                        "p_scale_base": p_base_addrs[scale_pos],
                        "block_len": d_scale_len,
                        "d_scale_base": scale_tensor.data_ptr(),
                        "source_block_len": p_scale_len,
                    }

        result = {
            "layer_name": layer_name,
            "pool_idx": pool_idx,
            "offload_id": offload_id,
            "main_components": tuple(zip(p_base_addrs[:main_tensor_count], cpu_ptrs, p_lens)),
            "indexer": indexer,
            "scale": scale,
            "source_block_capacities": source_block_capacities,
            "main_tensor_count": main_tensor_count,
            "source_cp_size": cp_size,
            "source_cp_rank": cp_rank,
            "cp_interleave_tokens": cp_interleave,
            "source_block_tokens": cp_block_tokens,
        }
        if main_tensor_count == 2:
            # Preserve the BF16 diagnostic fields and legacy descriptor fixtures.
            result.update(
                p_k_base=p_base_addrs[0], p_v_base=p_base_addrs[1],
                p_k_len=p_lens[0], p_v_len=p_lens[1],
                k_cpu_ptr=cpu_ptrs[0], v_cpu_ptr=cpu_ptrs[1],
            )
        return result

    @staticmethod
    def _main_components(layer: dict[str, Any]) -> tuple[tuple[int, int | None, int], ...]:
        if "main_components" in layer:
            return layer["main_components"]
        return (
            (layer["p_k_base"], layer["k_cpu_ptr"], layer["p_k_len"]),
            (layer["p_v_base"], layer["v_cpu_ptr"], layer["p_v_len"]),
        )

    def _hot_component_bases(self, layer: dict[str, Any], pool_slot: int) -> tuple[int, ...]:
        state = self._state
        if state.topk_main_bases:
            layer_id = layer["offload_id"]
            if layer_id >= len(state.topk_main_bases):
                raise RuntimeError(f"MembPull missing packed hot cache for {layer['layer_name']}")
            if not 0 <= pool_slot < state.topk_num_rows:
                raise RuntimeError("MembPull hot destination pool slot is out of range")
            bases = state.topk_main_bases[layer_id]
        else:
            if not state.topk_k_bases or not state.topk_v_bases:
                return ()
            layer_id = layer["offload_id"]
            if layer_id >= len(state.topk_k_bases) or layer_id >= len(state.topk_v_bases):
                raise RuntimeError(f"MembPull missing BF16 hot cache for {layer['layer_name']}")
            bases = (state.topk_k_bases[layer_id], state.topk_v_bases[layer_id])
        if len(bases) != len(self._main_components(layer)):
            raise RuntimeError(f"MembPull main/hot component count mismatch for {layer['layer_name']}")
        return bases

    def _wait_for_dest_blocks(
        self,
        ext_req_id: str,
        layer_name: str,
    ) -> tuple[list[int], list[int]]:
        state = self._state
        dest = state.dest_blocks_by_req.get(ext_req_id)
        if dest is not None:
            return dest

        timeout = DEST_BLOCK_WAIT_TIMEOUT
        deadline = time.monotonic() + timeout
        interval = DEST_BLOCK_WAIT_INTERVAL
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError(f"MembPull wait interrupted by stop event: req {ext_req_id}, layer {layer_name}")
        while time.monotonic() < deadline:
            if stop_event is not None:
                stop_event.wait(interval)
            dest = state.dest_blocks_by_req.get(ext_req_id)
            if dest is not None:
                logger.debug(
                    "MembPull D waited for destination blocks: req=%s, layer=%s",
                    ext_req_id,
                    layer_name,
                )
                return dest

        raise RuntimeError(f"MembPull has no destination blocks on D for req {ext_req_id} (layer {layer_name})")

    def _append_copy_sfa_tail_descriptors(
        self,
        layer: dict[str, Any],
        ext_req_id: str,
        p_main_block_ids: list[int],
        main_start_block: int,
        peer_chunks: list[np.ndarray],
        local_chunks: list[np.ndarray],
        length_chunks: list[np.ndarray],
    ) -> None:
        """D2D the last incomplete main block into this rank's circular tail."""
        state = self._state
        tail = state.copy_sfa_tail_by_req.get(ext_req_id)
        if tail is None or tail.tail_tokens <= 0:
            return
        hot_bases = self._hot_component_bases(layer, tail.pool_slot)
        if not hot_bases:
            return
        if state.block_size <= 0 or state.topk_row_tokens <= 0:
            return
        local_idx = tail.tail_block_index - main_start_block
        if local_idx < 0 or local_idx >= len(p_main_block_ids):
            return
        components = self._main_components(layer)
        if tail.tail_tokens > state.block_size or any(
            block_bytes % state.block_size for _, _, block_bytes in components
        ):
            raise RuntimeError("MembPull tail requires one partial block and block-aligned main KV bytes")
        ring_offset = (tail.tail_block_index % 2) * state.block_size
        dst_token = tail.pool_slot * state.topk_row_tokens + state.topk_hot_tokens + ring_offset
        p_block_id = int(p_main_block_ids[local_idx])
        peer = np.array(
            [
                p_base + p_block_id * block_bytes for p_base, _, block_bytes in components
            ],
            dtype=np.int64,
        )
        local = np.array(
            [
                base + dst_token * (block_bytes // state.block_size)
                for base, (_, _, block_bytes) in zip(hot_bases, components)
            ],
            dtype=np.int64,
        )
        length = np.array(
            [tail.tail_tokens * (block_bytes // state.block_size) for _, _, block_bytes in components],
            dtype=np.int64,
        )
        peer_chunks.append(peer)
        local_chunks.append(local)
        length_chunks.append(length)

    def _append_copy_sfa_dense_descriptors(
        self,
        layer: dict[str, Any],
        ext_req_id: str,
        p_main_block_ids: list[int],
        main_start_block: int,
        peer_chunks: list[np.ndarray],
        local_chunks: list[np.ndarray],
        length_chunks: list[np.ndarray],
    ) -> None:
        """D2D a whole short prompt densely into this rank's topk row (slot p = p)."""
        state = self._state
        dest = state.copy_sfa_tail_by_req.get(ext_req_id)
        if dest is None or not dest.dense or dest.kv_tokens <= 0:
            return
        hot_bases = self._hot_component_bases(layer, dest.pool_slot)
        if not hot_bases:
            return
        if state.block_size <= 0 or state.topk_row_tokens <= 0:
            return
        if dest.kv_tokens > state.topk_row_tokens - 2 * state.block_size:
            raise RuntimeError(
                f"MembPull fused_copy_sfa dense prompt exceeds the row hot region: "
                f"kv_tokens={dest.kv_tokens}, hot={state.topk_row_tokens - 2 * state.block_size}"
            )
        components = self._main_components(layer)
        if any(block_bytes % state.block_size for _, _, block_bytes in components):
            raise RuntimeError("MembPull dense prompt requires block-aligned main KV bytes")
        # Copy every logical block of the prompt into the row's hot region,
        # block b to row offset b*block_size. P may split large requests into
        # chunk handshakes; copy only the blocks this chunk carries (the
        # unsliced list, every-rank replicated, same as the tail path).
        total_blocks = -(-dest.kv_tokens // state.block_size)
        start = max(0, main_start_block)
        end = min(total_blocks, main_start_block + len(p_main_block_ids))
        if end <= start:
            return
        block_ids = np.array(
            p_main_block_ids[start - main_start_block : end - main_start_block],
            dtype=np.int64,
        )
        dst_blocks = np.arange(start, end, dtype=np.int64)
        dst_tokens = dest.pool_slot * state.topk_row_tokens + dst_blocks * state.block_size
        partial = np.minimum(dest.kv_tokens - dst_blocks * state.block_size, state.block_size)
        for (p_base, _, p_block_len), topk_base in zip(components, hot_bases):
            token_bytes = p_block_len // state.block_size
            # P-side blocks are not contiguous; _coalesce_desc merges only the
            # opportunistically contiguous runs in both address spaces.
            cp, cl, coalesced_lengths = _coalesce_desc(
                p_base + block_ids * p_block_len,
                topk_base + dst_tokens * token_bytes,
                partial * token_bytes,
            )
            peer_chunks.append(cp)
            local_chunks.append(cl)
            length_chunks.append(coalesced_lengths)

    @staticmethod
    def _validate_transfer_block_ids(block_ids: list[int], capacity: int | None, label: str) -> None:
        if any(type(block_id) is not int or block_id < 0 or (capacity is not None and block_id >= capacity)
               for block_id in block_ids):
            raise RuntimeError(f"MembPull {label} block id is invalid or outside component capacity")

    def _build_cp_req_descriptors(
        self, layer, ext_req_id, p_main_ids, p_indexer_ids, want_info,
        main_start, indexer_start, member, ratio, token_limit,
    ):
        state = self._state
        cp_size, cp_rank = layer["source_cp_size"], layer["source_cp_rank"]
        if cp_size != state.tp_size * ratio or cp_rank != self.tp_rank * ratio + member:
            raise ValueError("CP source contributor does not match the deterministic P/D TP manifest")
        if type(token_limit) is not int or token_limit < 0:
            raise ValueError("CP read is missing its valid global token endpoint")
        if state.copy_sfa_tail_by_req.get(ext_req_id) is not None:
            raise ValueError("CP reconstruction currently requires fused_overlap rather than fused_copy_sfa")
        destination_main, destination_indexer = self._wait_for_dest_blocks(ext_req_id, layer["layer_name"])
        capacities = layer["source_block_capacities"]
        main_count = layer["main_tensor_count"]
        self._validate_transfer_block_ids(p_main_ids, min(capacities[:main_count]), "CP source main")
        self._validate_transfer_block_ids(destination_main, state.num_blocks, "CP destination main")
        self._validate_transfer_block_ids(destination_indexer, state.num_blocks, "CP destination indexer")
        geometry = dict(
            destination_block_tokens=state.block_size, cp_size=cp_size, cp_rank=cp_rank,
            interleave_tokens=layer["cp_interleave_tokens"], token_limit=token_limit,
        )
        main_rows = reconstruct_rows(
            p_main_ids, main_start, destination_main,
            source_block_tokens=layer["source_block_tokens"][0], replicated=False, **geometry,
        )
        local, peer, lengths = [], [], []

        def append(rows, p_base, p_stride, d_base, row_bytes):
            if not rows:
                return
            p = np.array([p_base + s * p_stride + so * row_bytes for s, so, _, _, _ in rows], dtype=np.int64)
            d = np.array([d_base + b * state.block_size * row_bytes + off * row_bytes
                          for _, _, b, off, _ in rows], dtype=np.int64)
            n = np.array([count * row_bytes for *_, count in rows], dtype=np.int64)
            p, d, n = _coalesce_desc(p, d, n)
            peer.extend(p.tolist())
            local.extend(d.tolist())
            lengths.extend(n.tolist())

        for component, (p_base, d_base, block_bytes) in enumerate(self._main_components(layer)):
            source_tokens = layer["source_block_tokens"][component]
            if d_base is None or block_bytes % source_tokens:
                raise ValueError("Invalid CP main component row size")
            row_bytes = block_bytes // source_tokens
            if block_bytes != state.block_size * row_bytes:
                raise ValueError("CP main P/D physical block widths must match")
            append(main_rows, p_base, block_bytes, d_base, row_bytes)
        indexer_rows = []
        indexer = layer["indexer"]
        if indexer is not None:
            self._validate_transfer_block_ids(p_indexer_ids, min(capacities[main_count:]), "CP source indexer")
            indexer_rows = reconstruct_rows(
                p_indexer_ids, indexer_start, destination_indexer,
                source_block_tokens=layer["source_block_tokens"][main_count], replicated=True, **geometry,
            )
            global_start = indexer_start * layer["source_block_tokens"][main_count] * cp_size // state.block_size
            lo, hi = _tp_block_range(len(indexer_rows), member, ratio, global_start)
            indexer_rows = indexer_rows[lo:hi]
            if indexer["block_len"] % state.block_size:
                raise ValueError("Invalid CP replicated indexer row size")
            append(indexer_rows, indexer["p_dsa_base"], indexer["source_block_len"],
                   indexer["d_base"], indexer["block_len"] // state.block_size)
            scale = layer["scale"]
            if scale is not None:
                if "error" in scale or scale["block_len"] % state.block_size:
                    raise ValueError("Invalid CP replicated indexer scale layout")
                append(indexer_rows, scale["p_scale_base"], scale["source_block_len"],
                       scale["d_scale_base"], scale["block_len"] // state.block_size)
        info = None
        if want_info:
            info = dict(
                layer_name=layer["layer_name"], ext_req_id=ext_req_id, pool_idx=layer["pool_idx"],
                n_main=len(main_rows), n_indexer=len(indexer_rows),
                d_main_ids=[row[2] for row in main_rows], d_indexer_ids=[row[2] for row in indexer_rows],
                num_transfers=len(local), atomic_transfers=len(main_rows) * main_count + len(indexer_rows),
            )
        return local, peer, lengths, info

    def _build_req_descriptors(
        self,
        layer: dict[str, Any],
        ext_req_id: str,
        p_main_block_ids: list[int],
        p_indexer_block_ids: list[int],
        want_info: bool,
        main_start_block: int = 0,
        indexer_start_block: int = 0,
        group_member_idx: int = 0,
        ratio: int = 1,
        token_limit: int | None = None,
    ) -> tuple[list[int], list[int], list[int], dict[str, Any] | None]:
        state = self._state
        layer_name = layer["layer_name"]
        if layer.get("source_cp_size", 1) > 1:
            return self._build_cp_req_descriptors(
                layer, ext_req_id, p_main_block_ids, p_indexer_block_ids, want_info,
                main_start_block, indexer_start_block, group_member_idx, ratio, token_limit,
            )
        if any(type(offset) is not int or offset < 0 for offset in (main_start_block, indexer_start_block)):
            raise RuntimeError("MembPull block offset must be a nonnegative integer")
        source_capacities = layer.get("source_block_capacities")
        main_count = layer.get("main_tensor_count", len(self._main_components(layer)))
        self._validate_transfer_block_ids(
            p_main_block_ids, min(source_capacities[:main_count]) if source_capacities else None, "source main",
        )
        indexer_capacity = min(source_capacities[main_count:]) if source_capacities and layer["indexer"] else None
        self._validate_transfer_block_ids(p_indexer_block_ids, indexer_capacity, "source indexer")

        dest = self._wait_for_dest_blocks(ext_req_id, layer_name)
        all_d_main_ids, all_d_indexer_ids = dest
        self._validate_transfer_block_ids(all_d_main_ids, state.num_blocks, "destination main")
        self._validate_transfer_block_ids(all_d_indexer_ids, state.num_blocks, "destination indexer")
        # Only the group's first contributor (group_member_idx == 0) pulls main; the rest
        # skip it entirely. P broadcasts the full p_main_block_ids to every contributor, so
        # resolve/validate the main destination range only for the one that actually pulls
        # (a non-zero contributor may have no main destination range for this chunk).
        owns_main = group_member_idx == 0
        d_main_ids: list[int] = []
        if owns_main:
            main_end_block = main_start_block + len(p_main_block_ids)
            if main_end_block > len(all_d_main_ids):
                raise RuntimeError(
                    f"MembPull main destination range is incomplete for req {ext_req_id}: "
                    f"range=[{main_start_block}, {main_end_block}), "
                    f"allocated={len(all_d_main_ids)}"
                )
            d_main_ids = all_d_main_ids[main_start_block:main_end_block]
        indexer_end_block = indexer_start_block + len(p_indexer_block_ids)
        if indexer_end_block > len(all_d_indexer_ids):
            raise RuntimeError(
                f"MembPull indexer destination range is incomplete for req {ext_req_id}: "
                f"range=[{indexer_start_block}, {indexer_end_block}), "
                f"allocated={len(all_d_indexer_ids)}"
            )
        d_indexer_ids = all_d_indexer_ids[indexer_start_block:indexer_end_block]
        # Unequal P/D TP: this D rank is fed by `ratio` contributor P ranks. Split the
        # indexer (full per D rank) across the group so each contributor pulls 1/ratio.
        if ratio > 1 and d_indexer_ids:
            sub_start, sub_end = _tp_block_range(len(d_indexer_ids), group_member_idx, ratio, indexer_start_block)
            p_indexer_block_ids = p_indexer_block_ids[sub_start:sub_end]
            d_indexer_ids = d_indexer_ids[sub_start:sub_end]
        logger.debug(
            "MembPull D resolve dest: layer=%s, req=%s, p_main_ids=%s, "
            "p_indexer_ids=%s, d_main_cpu_ids=%s, d_indexer_hbm_ids=%s",
            layer_name,
            ext_req_id,
            p_main_block_ids,
            p_indexer_block_ids,
            d_main_ids,
            d_indexer_ids,
        )
        if not p_main_block_ids and not p_indexer_block_ids:
            raise RuntimeError(f"MembPull source block ids are empty for {layer_name}")

        components = self._main_components(layer)
        # Tail D2D uses the unsliced P main list: every D rank needs the last
        # incomplete block even when it does not own that CPU-pool range.
        p_main_block_ids_for_tail = p_main_block_ids

        peer_chunks: list[np.ndarray] = []
        local_chunks: list[np.ndarray] = []
        length_chunks: list[np.ndarray] = []
        n_main = 0
        n_indexer = 0

        # Main MLA is replicated across P ranks and already split across D TP; only the
        # group's first contributor pulls it, so it is neither duplicated nor fine-split.
        pull_main = all(cpu_ptr is not None for _, cpu_ptr, _ in components) and group_member_idx == 0
        if pull_main and len(p_main_block_ids) != len(d_main_ids):
            raise RuntimeError(
                f"MembPull main block count mismatch for req {ext_req_id}: "
                f"P={len(p_main_block_ids)}, D={len(d_main_ids)}"
            )
        if pull_main:
            owned_start, owned_end = _tp_block_range(
                len(d_main_ids),
                self.tp_rank,
                state.tp_size,
                main_start_block,
            )
            p_main_block_ids = p_main_block_ids[owned_start:owned_end]
            d_main_ids = d_main_ids[owned_start:owned_end]
        n_main = len(d_main_ids) if pull_main else 0
        if n_main:
            p_main = np.array(p_main_block_ids, dtype=np.int64)
            d_main = np.array(d_main_ids, dtype=np.int64)
            for p_base, cpu_ptr, block_bytes in components:
                cp, cl, coalesced_lengths = _coalesce_desc(
                    p_base + p_main * block_bytes,
                    cpu_ptr + d_main * block_bytes,
                    np.full(n_main, block_bytes, dtype=np.int64),
                )
                peer_chunks.append(cp)
                local_chunks.append(cl)
                length_chunks.append(coalesced_lengths)

        idx = layer["indexer"]
        if idx is not None and len(p_indexer_block_ids) != len(d_indexer_ids):
            raise RuntimeError(
                f"MembPull indexer block count mismatch for req {ext_req_id}: "
                f"P={len(p_indexer_block_ids)}, D={len(d_indexer_ids)}"
            )
        if idx is not None and d_indexer_ids:
            p_dsa_base, d_base = idx["p_dsa_base"], idx["d_base"]
            block_len = idx["block_len"]
            d_idx_arr = np.array(d_indexer_ids, dtype=np.int64)
            p_idx = np.array(p_indexer_block_ids, dtype=np.int64)
            logger.debug(
                "MembPull indexer %s: block_len=%d, D dsa_k shape=%s, blocks=%d",
                layer_name,
                block_len,
                idx["shape"],
                len(p_indexer_block_ids),
            )
            cp, cl, coalesced_lengths = _coalesce_desc(
                p_dsa_base + p_idx * block_len,
                d_base + d_idx_arr * block_len,
                np.full(len(p_idx), block_len, dtype=np.int64),
            )
            peer_chunks.append(cp)
            local_chunks.append(cl)
            length_chunks.append(coalesced_lengths)
            n_indexer = len(p_idx)

        scale = layer.get("scale")
        if scale is not None and d_indexer_ids:
            if "error" in scale:
                if scale["error"] == "p_addr_mismatch":
                    raise RuntimeError(
                        f"MembPull indexer scale {layer_name}: D is LIC8 (has scale "
                        f"tensor) but P exposed only {scale['p_n']} base addrs "
                        f"(no scale leg) -- P/D LIC8 config mismatch."
                    )
                raise RuntimeError(
                    f"MembPull indexer scale {layer_name}: D scale block_len="
                    f"{scale['d_scale_len']} not a multiple of P={scale['p_scale_len']} -- "
                    f"scale layout mismatch; refusing to transfer to avoid silent "
                    f"stale-scale corruption."
                )
            p_scale_base = scale["p_scale_base"]
            block_len = scale["block_len"]
            d_scale_base = scale["d_scale_base"]
            if d_indexer_ids:
                p_scale_arr = np.array(p_indexer_block_ids, dtype=np.int64)
                d_scale_arr = np.array(d_indexer_ids, dtype=np.int64)
                cp, cl, coalesced_lengths = _coalesce_desc(
                    p_scale_base + p_scale_arr * block_len,
                    d_scale_base + d_scale_arr * block_len,
                    np.full(len(p_scale_arr), block_len, dtype=np.int64),
                )
                peer_chunks.append(cp)
                local_chunks.append(cl)
                length_chunks.append(coalesced_lengths)

        self._append_copy_sfa_tail_descriptors(
            layer,
            ext_req_id,
            p_main_block_ids_for_tail,
            main_start_block,
            peer_chunks,
            local_chunks,
            length_chunks,
        )
        self._append_copy_sfa_dense_descriptors(
            layer,
            ext_req_id,
            p_main_block_ids_for_tail,
            main_start_block,
            peer_chunks,
            local_chunks,
            length_chunks,
        )

        if not peer_chunks:
            logger.debug(
                "MembPull _do_read: this rank owns no requested transfer for %s (main=%d, indexer=%d)",
                layer_name,
                n_main,
                n_indexer,
            )
            # Still report the (post-split) block ownership so the caller can tell a
            # legitimately empty contributor slice from a failed descriptor build.
            return (
                [],
                [],
                [],
                {
                    "layer_name": layer_name,
                    "ext_req_id": ext_req_id,
                    "d_main_ids": d_main_ids,
                    "d_indexer_ids": d_indexer_ids,
                    "n_main": n_main,
                    "n_indexer": n_indexer,
                    "num_transfers": 0,
                },
            )

        peer_ptrs = np.concatenate(peer_chunks).tolist()
        local_ptrs = np.concatenate(local_chunks).tolist()
        lengths = np.concatenate(length_chunks).tolist()

        info = None
        if want_info:
            info = {
                "layer_name": layer_name,
                "ext_req_id": ext_req_id,
                "pool_idx": layer["pool_idx"],
                "offload_id": layer["offload_id"],
                "d_main_ids": d_main_ids,
                "d_indexer_ids": d_indexer_ids,
                "n_main": n_main,
                "n_indexer": n_indexer,
                "num_transfers": len(local_ptrs),
                "atomic_transfers": len(components) * n_main + n_indexer * (1 + int(scale is not None)),
            }
        return local_ptrs, peer_ptrs, lengths, info

    def _log_read_result(self, read_info: dict[str, Any]) -> None:
        layer_name = read_info["layer_name"]
        logger.debug(
            "MembPull D finished read: layer=%s, req=%s, pool_idx=%d, "
            "main=%d/%d blocks, indexer=%d/%d blocks (scale split), transfers=%d",
            layer_name,
            read_info["ext_req_id"],
            read_info["pool_idx"],
            read_info["n_main"],
            len(read_info["d_main_ids"]),
            read_info["n_indexer"],
            len(read_info["d_indexer_ids"]),
            read_info["num_transfers"],
        )

    def _do_read_batch(
        self,
        layer_name: str,
        read_reqs: list[tuple[str, list[int], list[int], int, int]],
        p_session: str | None = None,
        p_layer_meta: dict[str, Any] | None = None,
        group_member_idx: int = 0,
        ratio: int = 1,
    ) -> None:
        if p_session is None:
            p_session = self._p_session
        if p_session is None:
            raise RuntimeError("MF_META not received before READ_READY_BATCH")

        layer = self._resolve_read_layer(layer_name, p_layer_meta)
        if layer is None:
            raise RuntimeError(f"MembPull cannot resolve P/D layout for {layer_name}")

        want_info = logger.isEnabledFor(logging.DEBUG)
        all_local_ptrs: list[int] = []
        all_peer_ptrs: list[int] = []
        all_lengths: list[int] = []
        read_infos: list[dict[str, Any]] = []
        for entry in read_reqs:
            ext_req_id, p_main_block_ids, p_indexer_block_ids, main_start_block, indexer_start_block = entry[:5]
            token_limit = entry[5] if len(entry) > 5 else None
            local_ptrs, peer_ptrs, lengths, read_info = self._build_req_descriptors(
                layer,
                ext_req_id,
                p_main_block_ids,
                p_indexer_block_ids,
                want_info,
                main_start_block,
                indexer_start_block,
                group_member_idx,
                ratio,
                token_limit,
            )
            if not local_ptrs:
                if layer.get("source_cp_size", 1) > 1:
                    continue
                owned_main_start, owned_main_end = _tp_block_range(
                    len(p_main_block_ids),
                    self.tp_rank,
                    self._state.tp_size,
                    main_start_block,
                )
                owns_requested_main = (
                    group_member_idx == 0
                    and all(cpu_ptr is not None for _, cpu_ptr, _ in self._main_components(layer))
                    and owned_main_end > owned_main_start
                )
                owns_requested_indexer = (
                    layer["indexer"] is not None and read_info is not None and bool(read_info["d_indexer_ids"])
                )
                if owns_requested_main or owns_requested_indexer:
                    raise RuntimeError(
                        f"MembPull built no transfer descriptors for layer {layer_name}, req {ext_req_id}"
                    )
                logger.debug(
                    "MembPull D skips local no-op: layer=%s, req=%s, P main blocks=%d, P indexer blocks=%d",
                    layer_name,
                    ext_req_id,
                    len(p_main_block_ids),
                    len(p_indexer_block_ids),
                )
                continue
            all_local_ptrs.extend(local_ptrs)
            all_peer_ptrs.extend(peer_ptrs)
            all_lengths.extend(lengths)
            if want_info:
                assert read_info is not None
                read_infos.append(read_info)

        if not all_local_ptrs:
            # This rank may own no main block in a small chunk and the layer may
            # have no rank-local indexer transfer. It still acknowledges
            # READ_DONE so its corresponding P rank can reuse the source.
            return

        if want_info:
            atomic_total = sum(r.get("atomic_transfers", 0) for r in read_infos)
            logger.debug(
                "MembPull D start batched memfabric read: layer=%s, reqs=%d, "
                "p_session=%s, transfers=%d (coalesced from %d)",
                layer_name,
                len(read_infos),
                p_session,
                len(all_local_ptrs),
                atomic_total,
            )
        ret = self.engine.batch_transfer_sync_read(p_session, all_local_ptrs, all_peer_ptrs, all_lengths)
        if ret != 0:
            raise RuntimeError(f"memfabric batch read failed for layer {layer_name}, ret={ret}")
        for read_info in read_infos:
            self._log_read_result(read_info)
