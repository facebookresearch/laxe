# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Wire format shared by the policy server and the RoboLab client (stdlib + numpy only).

Each message is a 4-byte big-endian frame length (capped at ``MAX_FRAME_BYTES``) followed by a
4-byte big-endian JSON metadata length, a UTF-8 JSON header describing plain JSON values plus
``{"__ndarray__": idx, "dtype": ..., "shape": [...]}`` references, and the concatenated contiguous
little-endian raw bytes of those arrays. Only allowlisted numeric/boolean dtypes are accepted.

The transport is unauthenticated TCP; keep the server bound to ``127.0.0.1`` (the default) and
connect only local or trusted clients.
"""

from __future__ import annotations

import json
import math
import socket
import struct
from typing import Any

import numpy as np

OP_INFO = "info"
OP_ACT = "act"

# Camera order of every request: wrist first (the decoder canvas puts it on top), then the
# two over-the-shoulder views.
VIEWS = ("wrist", "left", "right")

# DROID actions in the aligned action layout: width, the native joints and the gripper channel
# the env executes.
DROID_ACTION_WIDTH = 66
JOINT_SLICE = (48, 55)
GRIPPER_CHANNEL = 19
# State field carrying the last gripper command the env executed (0 or 1; 0 at reset).
LAST_GRIPPER_FIELD = "last_gripper_cmd"

MAX_FRAME_BYTES = 256 * 1024 * 1024
ALLOWED_DTYPES: frozenset[str] = frozenset(
    {"float16", "float32", "float64", "uint8", "int32", "int64", "bool"}
)
_NDARRAY_KEY = "__ndarray__"
_NDARRAY_FIELDS = frozenset({_NDARRAY_KEY, "dtype", "shape"})


class ProtocolError(ValueError):
    """Malformed, oversized, or disallowed wire-protocol frame."""


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _encode_value(obj: Any, blobs: list[memoryview]) -> Any:
    if isinstance(obj, np.ndarray):
        dtype_name = obj.dtype.name
        if dtype_name not in ALLOWED_DTYPES:
            raise ProtocolError(f"disallowed ndarray dtype: {obj.dtype!r}")
        le_dtype = np.dtype(dtype_name).newbyteorder("<")
        arr = np.ascontiguousarray(obj, dtype=le_dtype)
        idx = len(blobs)
        blobs.append(memoryview(arr.reshape(-1)).cast("B"))
        return {
            _NDARRAY_KEY: idx,
            "dtype": dtype_name,
            "shape": [int(d) for d in obj.shape],
        }
    if isinstance(obj, dict):
        if _NDARRAY_KEY in obj:
            raise ProtocolError(
                f"reserved key {_NDARRAY_KEY!r} cannot appear in a dict"
            )
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ProtocolError(
                    f"dict keys must be strings, got {type(k).__name__}"
                )
            out[k] = _encode_value(v, blobs)
        return out
    if isinstance(obj, (list, tuple)):
        return [_encode_value(v, blobs) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ProtocolError(f"non-finite scalar float: {val!r}")
        return val
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ProtocolError(f"non-finite scalar float: {obj!r}")
        return obj
    raise ProtocolError(f"unsupported wire value type: {type(obj).__name__}")


def _encode_parts(msg: dict[str, Any]) -> tuple[bytes, list[memoryview], int]:
    if not isinstance(msg, dict):
        raise ProtocolError(
            f"top-level message must be a dict, got {type(msg).__name__}"
        )
    blobs: list[memoryview] = []
    header = _encode_value(msg, blobs)
    try:
        meta_bytes = json.dumps(
            header, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"failed to encode JSON header: {exc}") from exc
    payload_len = 4 + len(meta_bytes) + sum(len(b) for b in blobs)
    if payload_len > MAX_FRAME_BYTES:
        raise ProtocolError(f"frame size {payload_len} exceeds limit {MAX_FRAME_BYTES}")
    return meta_bytes, blobs, payload_len


def encode_msg(msg: dict[str, Any]) -> bytes:
    """Serialize ``msg`` into payload bytes (without the outer 4-byte frame length)."""
    meta_bytes, blobs, payload_len = _encode_parts(msg)
    out = bytearray(payload_len)
    out[0:4] = struct.pack(">I", len(meta_bytes))
    pos = 4 + len(meta_bytes)
    out[4:pos] = meta_bytes
    for blob in blobs:
        end = pos + len(blob)
        out[pos:end] = blob
        pos = end
    return bytes(out)


def _reject_nonfinite(token: str) -> Any:
    raise ProtocolError(f"non-finite JSON constant: {token!r}")


def _parse_ndarray_ref(
    obj: dict[str, Any], max_bytes: int
) -> tuple[int, str, tuple[int, ...], int]:
    if set(obj.keys()) != _NDARRAY_FIELDS:
        raise ProtocolError(f"malformed ndarray reference keys: {sorted(obj.keys())}")
    idx = obj[_NDARRAY_KEY]
    if not _is_plain_int(idx) or idx < 0:
        raise ProtocolError(f"invalid ndarray index: {idx!r}")
    dtype_name = obj["dtype"]
    if not isinstance(dtype_name, str) or dtype_name not in ALLOWED_DTYPES:
        raise ProtocolError(f"disallowed ndarray dtype: {dtype_name!r}")
    shape = obj["shape"]
    if not isinstance(shape, list) or not all(
        _is_plain_int(d) and 0 <= d <= MAX_FRAME_BYTES for d in shape
    ):
        raise ProtocolError(f"invalid ndarray shape: {shape!r}")

    le_dtype = np.dtype(dtype_name).newbyteorder("<")
    if any(dim == 0 for dim in shape):
        nbytes = 0
    else:
        numel = 1
        for dim in shape:
            numel *= dim
            if numel * le_dtype.itemsize > max_bytes:
                raise ProtocolError(
                    f"ndarray shape {shape} ({dtype_name}) exceeds payload bytes ({max_bytes})"
                )
        nbytes = numel * le_dtype.itemsize
    return idx, dtype_name, tuple(shape), nbytes


def _collect_ndarray_refs(
    obj: Any,
    refs: dict[int, tuple[str, tuple[int, ...], int]],
    max_bytes: int,
) -> None:
    if isinstance(obj, dict):
        if _NDARRAY_KEY in obj:
            idx, dtype_name, shape_tuple, nbytes = _parse_ndarray_ref(obj, max_bytes)
            if idx in refs:
                raise ProtocolError(f"duplicate ndarray index {idx}")
            refs[idx] = (dtype_name, shape_tuple, nbytes)
            return
        for v in obj.values():
            _collect_ndarray_refs(v, refs, max_bytes)
        return
    if isinstance(obj, list):
        for v in obj:
            _collect_ndarray_refs(v, refs, max_bytes)


def _decode_ndarray_blobs(
    refs: dict[int, tuple[str, tuple[int, ...], int]],
    blob_mv: memoryview,
) -> list[np.ndarray]:
    n_arrays = len(refs)
    arrays: list[np.ndarray] = []
    offset = 0
    for idx in range(n_arrays):
        if idx not in refs:
            raise ProtocolError(
                f"missing ndarray index {idx} (indices must be contiguous 0..{n_arrays - 1})"
            )
        dtype_name, shape_tuple, nbytes = refs[idx]
        remaining = len(blob_mv) - offset
        if nbytes > remaining:
            raise ProtocolError(
                f"ndarray {idx} shape {list(shape_tuple)} ({dtype_name}) needs {nbytes} bytes, "
                f"only {remaining} left in payload"
            )
        le_dtype = np.dtype(dtype_name).newbyteorder("<")
        native_dtype = np.dtype(dtype_name)
        raw = blob_mv[offset : offset + nbytes]
        try:
            arr = (
                np.frombuffer(raw, dtype=le_dtype)
                .reshape(shape_tuple)
                .astype(native_dtype, copy=True)
            )
        except (ValueError, OverflowError) as exc:
            raise ProtocolError(
                f"invalid ndarray reshape {list(shape_tuple)}: {exc}"
            ) from exc
        arrays.append(arr)
        offset += nbytes
    if offset != len(blob_mv):
        raise ProtocolError(
            f"array payload length mismatch: consumed {offset} of {len(blob_mv)} bytes"
        )
    return arrays


def _resolve_value(obj: Any, arrays: list[np.ndarray]) -> Any:
    if isinstance(obj, dict):
        if _NDARRAY_KEY in obj:
            return arrays[obj[_NDARRAY_KEY]]
        return {k: _resolve_value(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_value(v, arrays) for v in obj]
    return obj


def decode_msg(payload: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Deserialize payload bytes (after the outer 4-byte frame length) into a dict."""
    mv = memoryview(payload)
    if len(mv) > MAX_FRAME_BYTES:
        raise ProtocolError(f"frame size {len(mv)} exceeds limit {MAX_FRAME_BYTES}")
    if len(mv) < 4:
        raise ProtocolError(f"frame too short ({len(mv)} bytes)")
    (meta_len,) = struct.unpack(">I", mv[:4])
    if 4 + meta_len > len(mv):
        raise ProtocolError(
            f"metadata length {meta_len} exceeds frame payload ({len(mv) - 4} bytes)"
        )
    try:
        header = json.loads(
            bytes(mv[4 : 4 + meta_len]).decode("utf-8"),
            parse_constant=_reject_nonfinite,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ProtocolError(f"invalid JSON metadata: {exc}") from exc
    if not isinstance(header, dict):
        raise ProtocolError(
            f"top-level message must be a JSON object, got {type(header).__name__}"
        )
    blob_mv = mv[4 + meta_len :]
    refs: dict[int, tuple[str, tuple[int, ...], int]] = {}
    try:
        _collect_ndarray_refs(header, refs, len(blob_mv))
        arrays = _decode_ndarray_blobs(refs, blob_mv)
        decoded = _resolve_value(header, arrays)
    except RecursionError as exc:
        raise ProtocolError("message nesting depth exceeded") from exc
    return decoded


def _recv_exactly(
    conn: socket.socket, n: int, *, allow_eof: bool = False
) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        part = conn.recv(n - len(buf))
        if not part:
            if allow_eof and not buf:
                return None
            raise ProtocolError(
                f"truncated frame: connection closed after {len(buf)} of {n} bytes"
            )
        buf += part
    return bytes(buf)


def send_msg(conn: socket.socket, msg: dict[str, Any]) -> None:
    meta_bytes, blobs, payload_len = _encode_parts(msg)
    conn.sendall(struct.pack(">II", payload_len, len(meta_bytes)))
    conn.sendall(meta_bytes)
    for blob in blobs:
        if len(blob):
            conn.sendall(blob)


def recv_msg(conn: socket.socket) -> dict[str, Any] | None:
    head = _recv_exactly(conn, 4, allow_eof=True)
    if head is None:
        return None
    (n,) = struct.unpack(">I", head)
    if n < 4:
        raise ProtocolError(f"frame length {n} is smaller than header size")
    if n > MAX_FRAME_BYTES:
        raise ProtocolError(f"frame size {n} exceeds limit {MAX_FRAME_BYTES}")
    body = _recv_exactly(conn, n)
    assert body is not None
    return decode_msg(body)


class PolicyClient:
    """Blocking client for the policy server."""

    def __init__(
        self, host: str = "127.0.0.1", port: int = 8001, timeout_s: float = 900.0
    ):
        self._addr = (str(host), int(port))
        self._timeout = float(timeout_s)
        self._sock: socket.socket | None = None

    def wait_ready(self, deadline_s: float = 2400.0, every_s: float = 5.0) -> None:
        import time

        t0 = time.time()
        while time.time() - t0 < deadline_s:
            try:
                socket.create_connection(self._addr, timeout=10.0).close()
                return
            except OSError:
                time.sleep(every_s)
        raise TimeoutError(
            f"policy server {self._addr} did not come up in {deadline_s:.0f}s"
        )

    def call(self, msg: dict[str, Any]) -> dict[str, Any]:
        if self._sock is None:
            self._sock = socket.create_connection(self._addr, timeout=self._timeout)
            self._sock.settimeout(self._timeout)
        try:
            send_msg(self._sock, msg)
            rep = recv_msg(self._sock)
        except Exception:
            self.close()
            raise
        if rep is None:
            self.close()
            raise ConnectionError("policy server closed the connection")
        if "error" in rep:
            raise RuntimeError(f"policy server error: {rep['error']}")
        return rep

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def __enter__(self) -> PolicyClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
