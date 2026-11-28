"""Blob encoding of committed tensors (vgen/blob.py): layout, strict decoding, blob counts,
transaction planning and the KZG backends."""
import hashlib
import os
import shutil

import numpy as np
import pytest

from vgen import blob as B
from vgen.spec import derive_gaussian, image_digest, latent_digest

H = lambda b: hashlib.sha256(b).digest()  # noqa: E731
HAS_CAST = shutil.which(B.foundry_bin("cast")) is not None or os.path.exists(B.foundry_bin("cast"))


def _latent(shape, seed=0):
    return derive_gaussian(seed, "blob-test", 0, shape)


def _image(h, w):
    return (np.arange(h * w * 3, dtype=np.int64) * 7 % 256).astype(np.uint8).reshape(h, w, 3)


def test_framing_known_answer():
    payload = b"hello blob world"
    (blob,) = B.simple31_encode(payload)
    assert len(blob) == B.BYTES_PER_BLOB == 131072
    assert blob[:32] == b"\x00" + (16).to_bytes(8, "big") + b"\x00" * 23
    assert blob[32:64] == b"\x00" + payload + b"\x00" * 15
    assert not any(blob[64:])
    assert B.simple31_decode([blob]) == payload


def test_every_field_element_is_canonical():
    rng = np.random.default_rng(0)
    payload = rng.integers(0, 256, size=300_000, dtype=np.uint8).tobytes()  # all-0xff runs included below
    payload += b"\xff" * 1000
    blobs = B.simple31_encode(payload)
    for blob in blobs:
        fes = B.field_elements(blob)
        assert len(fes) == B.FIELD_ELEMENTS_PER_BLOB
        assert max(fes) < 2**248 < B.BLS_MODULUS
    assert B.simple31_decode(blobs) == payload


def test_payload_header_layout():
    a = np.array([[1.0, -2.0]], dtype=np.float32)
    p = B.encode_payload(a, "latent", 5)
    assert p[:4] == b"VGB2" and p[4:8] == bytes([1, 1, 2, 0])
    assert p[8:12] == (5).to_bytes(4, "big")
    assert p[12:20] == (1).to_bytes(4, "big") + (2).to_bytes(4, "big")
    assert p[20:28] == (8).to_bytes(8, "big")
    assert p[28:60] == latent_digest(a)
    assert p[60:] == a.tobytes()
    assert len(p) == B.payload_len(a.shape, "float32") == B.header_len(2) + 8


@pytest.mark.parametrize("shape,kind,blobs", [
    ((1, 4, 16, 16), "latent", 1),  # SD1.5 128 px (E8 demo)
    ((1, 4, 64, 64), "latent", 1),  # SD1.5 512 px
    ((1, 4, 128, 128), "latent", 3),  # SDXL 1024 px
    ((128, 128, 3), "image", 1),
    ((512, 512, 3), "image", 7),
    ((1024, 1024, 3), "image", 25),
])
def test_blob_counts_for_model_sizes(shape, kind, blobs):
    dtype = "float32" if kind == "latent" else "uint8"
    assert B.num_blobs(B.payload_len(shape, dtype)) == blobs


def test_blob_count_boundaries():
    cap = (B.FIELD_ELEMENTS_PER_BLOB - 1) * B.FE_BYTES  # one element holds the length
    assert B.num_blobs(cap) == 1 and B.num_blobs(cap + 1) == 2
    assert len(B.simple31_encode(b"\x01" * cap)) == 1
    two = B.simple31_encode(b"\x01" * (cap + 1))
    assert len(two) == 2 and two[1][:2] == b"\x00\x01" and not any(two[1][32:])


@pytest.mark.parametrize("shape", [(1, 4, 2, 2), (1, 4, 64, 64), (1, 4, 128, 128), (3, 5, 7)])
def test_latent_roundtrip(shape):
    a = _latent(shape)
    blobs = B.encode_object(a, "latent", 9)
    meta, back = B.decode_object(blobs)
    assert back.dtype == np.float32 and np.array_equal(back, a)
    assert meta == {"kind": "latent", "dtype": "float32", "shape": shape, "leaf": 9, "byte_length": a.nbytes,
                    "content_digest": latent_digest(a)}


def test_image_roundtrip():
    img = _image(512, 512)
    blobs = B.encode_object(img, "image", 33)
    assert len(blobs) == 7
    meta, back = B.decode_object(blobs)
    assert np.array_equal(back, img) and meta["content_digest"] == image_digest(img)


def test_input_validation():
    with pytest.raises(ValueError):
        B.encode_payload(_latent((2, 2)).astype(np.float64), "latent", 1)
    with pytest.raises(ValueError):
        B.encode_payload(np.zeros((2, 2), np.uint8), "image", 1)
    with pytest.raises(ValueError):
        B.simple31_encode(b"")


def test_strict_decoding_rejects_malformed_blobs():
    a = _latent((1, 4, 8, 8))
    good = B.encode_object(a, "latent", 3)
    bad = bytearray(good[0])
    bad[32 * 10] = 1  # non-zero top byte (value could exceed the field)
    with pytest.raises(B.BlobDecodeError):
        B.decode_object([bytes(bad)])
    bad = bytearray(good[0])
    bad[-1] = 7  # garbage after the payload
    with pytest.raises(B.BlobDecodeError):
        B.decode_object([bytes(bad)])
    with pytest.raises(B.BlobDecodeError):
        B.decode_object(good + [bytes(B.BYTES_PER_BLOB)])  # extra blob
    with pytest.raises(B.BlobDecodeError):
        B.decode_object([good[0][:-1]])  # wrong size
    bad = bytearray(good[0])
    bad[1:9] = (999).to_bytes(8, "big")  # length field lies
    with pytest.raises(B.BlobDecodeError):
        B.decode_object([bytes(bad)])
    p = bytearray(B.encode_payload(a, "latent", 3))
    p[-1] ^= 1  # tensor byte changed but the header digest kept
    with pytest.raises(B.BlobDecodeError, match="content digest"):
        B.decode_object(B.simple31_encode(bytes(p)))
    p = bytearray(B.encode_payload(a, "latent", 3))
    p[0] = ord("X")
    with pytest.raises(B.BlobDecodeError, match="magic"):
        B.decode_object(B.simple31_encode(bytes(p)))


def test_versioned_hash_rule():
    c = bytes(range(48))
    assert B.versioned_hash(c) == b"\x01" + H(c)[1:]
    with pytest.raises(ValueError):
        B.versioned_hash(c[:47])


def test_plan_delivery_fills_transactions():
    # SD1.5 512 px, T = 30, k = 4 without overlaps: 11 single-blob states + a 7-blob image
    objs = [(leaf, 1) for leaf in (1, 3, 4, 9, 10, 15, 16, 22, 23, 31, 32)] + [(33, 7)]
    txs = B.plan_delivery(objs)
    assert len(txs) == 3 and all(sum(c.length for c in tx) <= 6 for tx in txs)
    assert sum(c.length for tx in txs for c in tx) == 18
    for tx in txs:  # chunk positions are contiguous inside each transaction
        pos = 0
        for c in tx:
            assert c.tx_index == pos
            pos += c.length
    image = [c for tx in txs for c in tx if c.leaf == 33]
    assert [(c.start, c.length) for c in image] == [(0, 1), (1, 6)]
    # an SDXL image of 25 blobs needs five transactions on its own
    assert [c.length for tx in B.plan_delivery([(33, 25)]) for c in tx] == [6, 6, 6, 6, 1]


@pytest.mark.skipif(not HAS_CAST, reason="Foundry cast not installed")
def test_foundry_backend_matches_encoding_and_known_answer():
    # known answer: KZG commitment (mainnet trusted setup) computed by Foundry 1.8.5 / c-kzg
    sc = B.sidecar_for_payload(b"hello blob world")
    assert sc.versioned_hashes == [bytes.fromhex("0108ce10c4b7463064464fa2869066a683215f199ae4ae451ef4bd9f857b1c54")]
    a = _latent((1, 4, 2, 2), seed=3)
    s1, s2 = B.object_sidecar(a, "latent", 1), B.object_sidecar(a, "latent", 1)
    assert s1.blobs == B.encode_object(a, "latent", 1)  # Foundry built exactly our blobs
    assert s1.versioned_hashes == s2.versioned_hashes  # deterministic
    assert s1.versioned_hashes[0][:1] == b"\x01" and len(s1.commitments[0]) == 48 and len(s1.proofs[0]) == 48
    assert B.object_sidecar(a, "latent", 2).versioned_hashes != s1.versioned_hashes  # the leaf is in the header
    big = B.object_sidecar(_latent((1, 4, 128, 128)), "latent", 1)
    assert len(big.blobs) == len(big.versioned_hashes) == 3


@pytest.mark.skipif(B.kzg_backend() != "ckzg", reason="ckzg + trusted setup not available")
def test_ckzg_backend_agrees_with_foundry():  # pragma: no cover - not installed in this project
    a = _latent((1, 4, 2, 2), seed=4)
    assert B._ckzg_sidecar(B.encode_payload(a, "latent", 1)).versioned_hashes == \
        B._cast_sidecar(B.encode_payload(a, "latent", 1)).versioned_hashes


def test_huge_header_dims_rejected_without_overflow():
    """dims whose product overflows int64 must not wrap around to a plausible length."""
    a = _latent((1, 4, 2, 2))
    p = bytearray(B.encode_payload(a, "latent", 1))
    p[12:28] = (2**32 - 1).to_bytes(4, "big") * 4  # 4 dims of 2^32 - 1
    with pytest.raises(B.BlobDecodeError, match="length"):
        B.decode_object(B.simple31_encode(bytes(p)))
