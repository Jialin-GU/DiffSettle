"""EIP-4844 blob encoding of committed tensors (leaf v2) and KZG versioned hashes.

Canonical encoding "simple31-v1" of one object (a latent state or the image):

    header  = b"VGB2" | u8 kind | u8 dtype | u8 ndim | u8 0 | u32 leaf | u32 dim[ndim]
              | u64 byte_length | content_digest (32 bytes, vgen.spec.tensor_digest of the raw tensor)
    payload = header || raw C-order little-endian tensor bytes            (all integers big-endian)

The payload is written as 32-byte field elements and cut into blobs of 4096 field elements:

    FE 0    = 0x00 || u64be(len(payload)) || 0^23
    FE 1..  = 0x00 || next 31 payload bytes (the last one zero padded)
    the rest of the last blob is zero.

Every field element starts with a zero byte, so its value is < 2^248 < BLS12-381 modulus. This is
byte-for-byte the layout of alloy's `SimpleCoder`, which Foundry uses for `cast mktx/send --blob
--path`, so Foundry can build the very same blobs (with KZG commitments and proofs) offline when the
c-kzg Python bindings are not installed. Decoding is strict, so the encoding is a bijection.

KZG backends, in order of preference:
  1. `ckzg` (c-kzg-4844 bindings) with a trusted-setup file in $VGEN_KZG_TRUSTED_SETUP
     [not installed in this project: this path is written but untested];
  2. Foundry `cast mktx --blob --eip4844 --path payload` (offline, signed with a throwaway key),
     decoded with `cast decode-transaction`; the blobs Foundry built are checked against ours.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np

from .spec import tensor_digest

FE_BYTES = 31  # payload bytes per field element
FIELD_ELEMENTS_PER_BLOB = 4096
BYTES_PER_BLOB = 32 * FIELD_ELEMENTS_PER_BLOB  # 131072
GAS_PER_BLOB = 1 << 17  # blob gas per blob (EIP-4844)
MAX_BLOBS_PER_TX = 6  # EIP-7594 per-transaction cap
BLS_MODULUS = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
VERSIONED_HASH_VERSION_KZG = b"\x01"
ENCODING = "simple31-v1"
MAGIC = b"VGB2"
KINDS = {"latent": 1, "image": 2}
DTYPES = {"float32": 1, "uint8": 2}
_KIND_NAMES = {v: k for k, v in KINDS.items()}
_DTYPE_NAMES = {v: k for k, v in DTYPES.items()}
_SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


class BlobDecodeError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------
# Payload (header + raw bytes)
# ---------------------------------------------------------------------------------------------
def encode_payload(arr: np.ndarray, kind: str, leaf: int) -> bytes:
    a = np.ascontiguousarray(arr)
    if kind == "latent" and a.dtype != np.float32:
        raise ValueError("committed latents must be float32")
    if kind == "image" and (a.dtype != np.uint8 or a.ndim != 3):
        raise ValueError("committed images must be uint8 HxWxC")
    if a.dtype.byteorder == ">":
        raise ValueError("big-endian arrays are not canonical")
    if not 1 <= a.ndim <= 8:
        raise ValueError("ndim must be 1..8")
    raw = a.tobytes(order="C")
    header = (MAGIC + bytes([KINDS[kind], DTYPES[a.dtype.name], a.ndim, 0]) + int(leaf).to_bytes(4, "big")
              + b"".join(int(d).to_bytes(4, "big") for d in a.shape) + len(raw).to_bytes(8, "big")
              + tensor_digest(a, kind))
    return header + raw


def header_len(ndim: int) -> int:
    return 12 + 4 * ndim + 8 + 32


def payload_len(shape, dtype: str) -> int:
    return header_len(len(shape)) + math.prod(int(d) for d in shape) * np.dtype(dtype).itemsize


def num_blobs(payload_bytes: int) -> int:
    fes = 1 + -(-payload_bytes // FE_BYTES)
    return -(-fes // FIELD_ELEMENTS_PER_BLOB)


def decode_payload(payload: bytes) -> tuple[dict, np.ndarray]:
    if len(payload) < 12 or payload[:4] != MAGIC:
        raise BlobDecodeError("bad magic")
    kind, dtype, ndim, reserved = payload[4], payload[5], payload[6], payload[7]
    if kind not in _KIND_NAMES or dtype not in _DTYPE_NAMES or not 1 <= ndim <= 8 or reserved != 0:
        raise BlobDecodeError("bad header fields")
    hl = header_len(ndim)
    if len(payload) < hl:
        raise BlobDecodeError("truncated header")
    leaf = int.from_bytes(payload[8:12], "big")
    shape = tuple(int.from_bytes(payload[12 + 4 * i:16 + 4 * i], "big") for i in range(ndim))
    o = 12 + 4 * ndim
    byte_length = int.from_bytes(payload[o:o + 8], "big")
    content = payload[o + 8:o + 40]
    np_dtype = np.dtype(_DTYPE_NAMES[dtype]).newbyteorder("<")
    if byte_length != math.prod(shape) * np_dtype.itemsize or len(payload) != hl + byte_length:
        raise BlobDecodeError("length mismatch")
    arr = np.frombuffer(payload[hl:], dtype=np_dtype).reshape(shape).copy()
    kind_name = _KIND_NAMES[kind]
    if kind_name == "image" and (arr.dtype != np.uint8 or arr.ndim != 3):
        raise BlobDecodeError("image must be uint8 HxWxC")
    if tensor_digest(arr, kind_name) != content:
        raise BlobDecodeError("content digest mismatch")
    return {"kind": kind_name, "dtype": arr.dtype.name, "shape": shape, "leaf": leaf,
            "byte_length": byte_length, "content_digest": content}, arr


# ---------------------------------------------------------------------------------------------
# Field-element framing (alloy SimpleCoder layout)
# ---------------------------------------------------------------------------------------------
def simple31_encode(payload: bytes) -> list[bytes]:
    if len(payload) == 0:
        raise ValueError("empty payload")
    parts = [b"\x00" + len(payload).to_bytes(8, "big") + b"\x00" * 23]
    for i in range(0, len(payload), FE_BYTES):
        chunk = payload[i:i + FE_BYTES]
        parts.append(b"\x00" + chunk + b"\x00" * (FE_BYTES - len(chunk)))
    stream = b"".join(parts)
    n = -(-len(stream) // BYTES_PER_BLOB)
    stream += b"\x00" * (n * BYTES_PER_BLOB - len(stream))
    return [stream[i * BYTES_PER_BLOB:(i + 1) * BYTES_PER_BLOB] for i in range(n)]


def simple31_decode(blobs: list[bytes]) -> bytes:
    """Strict inverse of simple31_encode (minimal blob count, zero top bytes, zero padding)."""
    if not blobs or any(len(b) != BYTES_PER_BLOB for b in blobs):
        raise BlobDecodeError("blobs must be 131072 bytes each")
    stream = b"".join(blobs)
    fes = [stream[i:i + 32] for i in range(0, len(stream), 32)]
    if any(fe[0] != 0 for fe in fes):
        raise BlobDecodeError("field element with a non-zero top byte")
    head = fes[0]
    if head[9:] != b"\x00" * 23:
        raise BlobDecodeError("bad length element")
    length = int.from_bytes(head[1:9], "big")
    if length == 0 or num_blobs(length) != len(blobs):
        raise BlobDecodeError("blob count does not match the length")
    used = -(-length // FE_BYTES)
    data = b"".join(fe[1:] for fe in fes[1:1 + used])
    if any(data[length:]) or any(any(fe) for fe in fes[1 + used:]):
        raise BlobDecodeError("non-zero padding")
    return data[:length]


def encode_object(arr: np.ndarray, kind: str, leaf: int) -> list[bytes]:
    return simple31_encode(encode_payload(arr, kind, leaf))


def decode_object(blobs: list[bytes]) -> tuple[dict, np.ndarray]:
    return decode_payload(simple31_decode(blobs))


def field_elements(blob: bytes) -> list[int]:
    return [int.from_bytes(blob[i:i + 32], "big") for i in range(0, BYTES_PER_BLOB, 32)]


# ---------------------------------------------------------------------------------------------
# KZG commitments and versioned hashes
# ---------------------------------------------------------------------------------------------
def versioned_hash(commitment: bytes) -> bytes:
    if len(commitment) != 48:
        raise ValueError("KZG commitments are 48-byte compressed G1 points")
    return VERSIONED_HASH_VERSION_KZG + hashlib.sha256(commitment).digest()[1:]


@dataclass
class Sidecar:
    blobs: list[bytes]
    commitments: list[bytes]
    proofs: list[bytes]
    versioned_hashes: list[bytes] = field(default_factory=list)
    backend: str = ""

    def __post_init__(self):
        if not self.versioned_hashes:
            self.versioned_hashes = [versioned_hash(c) for c in self.commitments]


def foundry_bin(name: str) -> str:
    exe = name + (".exe" if os.name == "nt" else "")
    for d in (os.environ.get("FOUNDRY_BIN", ""), os.path.expanduser(os.path.join("~", ".foundry", "bin"))):
        p = os.path.join(d, exe)
        if d and os.path.exists(p):
            return p
    return exe  # rely on PATH


def _ckzg_settings():
    try:
        import ckzg  # noqa: F401
    except ImportError:
        return None
    path = os.environ.get("VGEN_KZG_TRUSTED_SETUP")
    if not path or not os.path.exists(path):
        return None
    import ckzg

    return ckzg.load_trusted_setup(path, 0)


_CKZG = None
_CKZG_CHECKED = False


def kzg_backend() -> str:
    global _CKZG, _CKZG_CHECKED
    if not _CKZG_CHECKED:
        _CKZG, _CKZG_CHECKED = _ckzg_settings(), True
    return "ckzg" if _CKZG is not None else "foundry-cast"


def _ckzg_sidecar(payload: bytes) -> Sidecar:  # pragma: no cover - ckzg is not installed here
    import ckzg

    blobs = simple31_encode(payload)
    comms = [bytes(ckzg.blob_to_kzg_commitment(b, _CKZG)) for b in blobs]
    proofs = [bytes(ckzg.compute_blob_kzg_proof(b, c, _CKZG)) for b, c in zip(blobs, comms)]
    return Sidecar(blobs, comms, proofs, backend="ckzg")


def _throwaway_key() -> str:
    while True:
        k = int.from_bytes(secrets.token_bytes(32), "big")
        if 0 < k < _SECP256K1_N:
            return "0x" + k.to_bytes(32, "big").hex()


def _cast_sidecar(payload: bytes) -> Sidecar:
    """Let Foundry (alloy SimpleCoder + c-kzg) build the blobs of `payload` in an offline blob
    transaction signed by a throwaway key that never holds funds; return the decoded sidecar."""
    cast = foundry_bin("cast")
    fd, path = tempfile.mkstemp(prefix="vgen-blob-", suffix=".bin")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        r = subprocess.run([cast, "mktx", "--blob", "--eip4844", "--path", path, "--private-key", _throwaway_key(),
                            "--chain", "31337", "--nonce", "0", "--gas-limit", "100000", "--gas-price", "1",
                            "--priority-gas-price", "1", "--blob-gas-price", "1",
                            "0x0000000000000000000000000000000000000001"],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"cast mktx failed: {r.stderr.strip()[:500]}")
        d = subprocess.run([cast, "decode-transaction"], input=r.stdout.strip(), capture_output=True, text=True)
        if d.returncode:
            raise RuntimeError(f"cast decode-transaction failed: {d.stderr.strip()[:500]}")
    finally:
        os.remove(path)
    tx = json.loads(d.stdout)
    unhex = lambda xs: [bytes.fromhex(x[2:]) for x in xs]  # noqa: E731
    sc = Sidecar(unhex(tx["blobs"]), unhex(tx["commitments"]), unhex(tx["proofs"]), backend="foundry-cast")
    if sc.blobs != simple31_encode(payload):
        raise RuntimeError("Foundry built different blobs than vgen.blob.simple31_encode")
    if sc.versioned_hashes != unhex(tx["blobVersionedHashes"]):
        raise RuntimeError("versioned hashes do not match the commitments")
    return sc


def sidecar_for_payload(payload: bytes) -> Sidecar:
    return _ckzg_sidecar(payload) if kzg_backend() == "ckzg" else _cast_sidecar(payload)


def object_sidecar(arr: np.ndarray, kind: str, leaf: int) -> Sidecar:
    return sidecar_for_payload(encode_payload(arr, kind, leaf))


# ---------------------------------------------------------------------------------------------
# Splitting a response into transactions of at most MAX_BLOBS_PER_TX blobs
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Chunk:
    leaf: int
    start: int  # first blob of the object carried in this transaction
    length: int  # number of the object's blobs carried here
    tx_index: int  # position of the chunk's first blob in the transaction's blob list


def plan_delivery(objects: list[tuple[int, int]], max_per_tx: int = MAX_BLOBS_PER_TX) -> list[list[Chunk]]:
    """objects: (leaf, number of blobs) in delivery order. Fills every transaction up to `max_per_tx`
    blobs (fewest transactions); an object that does not fit in the space left is split, and the
    contract collects its chunks across transactions."""
    txs: list[list[Chunk]] = []
    cur: list[Chunk] = []
    used = 0
    for leaf, n in objects:
        start = 0
        while start < n:
            if used == max_per_tx:
                txs.append(cur)
                cur, used = [], 0
            take = min(n - start, max_per_tx - used)
            cur.append(Chunk(leaf, start, take, used))
            used += take
            start += take
    if cur:
        txs.append(cur)
    return txs
