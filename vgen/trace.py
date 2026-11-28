"""Commitment to one generation job, openings for challenged steps, and trace storage."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from .spec import (MerkleTree, image_digest, image_leaf, job_digest, latent_digest, num_leaves, state_leaf,
                   verify_proof)


@dataclass
class Commitment:
    job: dict
    leaves: list[bytes]
    tree: MerkleTree

    @property
    def root(self) -> bytes:
        return self.tree.root

    @property
    def num_steps(self) -> int:
        return len(self.leaves) - 3


def commit(job: dict, states: list[np.ndarray], image: np.ndarray) -> Commitment:
    if job.get("num_steps") != len(states) - 1:
        raise ValueError("job.num_steps must equal len(states) - 1")
    leaves = [job_digest(job)] + [latent_digest(s) for s in states] + [image_digest(image)]
    return Commitment(job, leaves, MerkleTree(leaves))


def open_state(c: Commitment, states: list[np.ndarray], i: int) -> dict:
    return {"index": state_leaf(i), "data": states[i], "proof": c.tree.proof(state_leaf(i))}


def open_image(c: Commitment, image: np.ndarray) -> dict:
    return {"index": image_leaf(c.num_steps), "data": image, "proof": c.tree.proof(image_leaf(c.num_steps))}


def check_opening(root: bytes, num_steps: int, opening: dict, kind: str) -> bool:
    digest = latent_digest(opening["data"]) if kind == "latent" else image_digest(opening["data"])
    return verify_proof(root, digest, opening["index"], num_leaves(num_steps), opening["proof"])


def check_job_leaf(root: bytes, job: dict, proof: list[bytes]) -> bool:
    return verify_proof(root, job_digest(job), 0, num_leaves(job["num_steps"]), proof)


# ---------------------------------------------------------------------------------------------
# Storage (no pickle: .npy for latents, PNG for the image, JSON manifest)
# ---------------------------------------------------------------------------------------------
def save_trace(path: str, c: Commitment, states: list[np.ndarray], image: np.ndarray, extra: dict | None = None):
    from PIL import Image

    os.makedirs(path, exist_ok=True)
    np.save(os.path.join(path, "states.npy"), np.stack(states).astype(np.float32), allow_pickle=False)
    Image.fromarray(image).save(os.path.join(path, "image.png"))
    manifest = {"job": c.job, "root": c.root.hex(), "leaves": [d.hex() for d in c.leaves], **(extra or {})}
    with open(os.path.join(path, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)


def load_trace(path: str) -> tuple[dict, list[np.ndarray], np.ndarray]:
    from PIL import Image

    with open(os.path.join(path, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    states = list(np.load(os.path.join(path, "states.npy"), allow_pickle=False))
    image = np.asarray(Image.open(os.path.join(path, "image.png")).convert("RGB"))
    return manifest, states, image


# ---------------------------------------------------------------------------------------------
# Commitment v2: state and image leaves commit to EIP-4844 blob versioned hashes (leaf v2,
# vgen/spec.py::leaf_v2; encoding and KZG in vgen/blob.py). The v1 functions above are unchanged.
# ---------------------------------------------------------------------------------------------
from typing import Callable  # noqa: E402

from .blob import Sidecar, decode_object, num_blobs, object_sidecar, payload_len  # noqa: E402
from .spec import descriptor_hash, leaf_v2  # noqa: E402


@dataclass
class EvidenceObject:
    leaf: int
    kind: str  # "latent" | "image"
    shape: tuple
    descriptor_hash: bytes
    content_digest: bytes
    byte_length: int
    sidecar: Sidecar

    @property
    def vhashes(self) -> list[bytes]:
        return self.sidecar.versioned_hashes

    @property
    def n_blobs(self) -> int:
        return len(self.sidecar.blobs)

    @property
    def digest(self) -> bytes:
        return leaf_v2(self.leaf, self.descriptor_hash, self.content_digest, self.byte_length, self.vhashes)


@dataclass
class CommitmentV2:
    job: dict
    objects: dict  # leaf -> EvidenceObject, leaves 1 .. T + 2
    leaves: list[bytes]
    tree: MerkleTree
    image_digest: bytes

    @property
    def root(self) -> bytes:
        return self.tree.root

    @property
    def num_steps(self) -> int:
        return len(self.leaves) - 3


def evidence_object(arr: np.ndarray, kind: str, leaf: int,
                    sidecar_fn: Callable[[np.ndarray, str, int], Sidecar] = object_sidecar) -> EvidenceObject:
    a = np.ascontiguousarray(arr)
    content = latent_digest(a) if kind == "latent" else image_digest(a)
    return EvidenceObject(leaf, kind, tuple(a.shape), descriptor_hash(kind, a.dtype.name, a.shape), content,
                          a.nbytes, sidecar_fn(a, kind, leaf))


def commit_v2(job: dict, states: list[np.ndarray], image: np.ndarray,
              sidecar_fn: Callable[[np.ndarray, str, int], Sidecar] = object_sidecar,
              workers: int = 1) -> CommitmentV2:
    """The prover computes the blobs (and their KZG commitments) of every state and the image at
    generation time, because each leaf commits to the versioned hashes before any challenge.
    `workers` > 1 runs the (subprocess-bound) KZG backend in a thread pool."""
    if job.get("num_steps") != len(states) - 1:
        raise ValueError("job.num_steps must equal len(states) - 1")
    T = len(states) - 1
    todo = [(s, "latent", state_leaf(i)) for i, s in enumerate(states)] + [(image, "image", image_leaf(T))]
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(workers) as ex:
            built = list(ex.map(lambda t: evidence_object(t[0], t[1], t[2], sidecar_fn), todo))
    else:
        built = [evidence_object(a, kind, leaf, sidecar_fn) for a, kind, leaf in todo]
    objs = {o.leaf: o for o in built}
    leaves = [job_digest(job)] + [objs[leaf].digest for leaf in range(1, T + 3)]
    return CommitmentV2(job, objs, leaves, MerkleTree(leaves), image_digest(image))


def open_v2(c: CommitmentV2, leaf: int) -> dict:
    o = c.objects[leaf]
    return {"leaf": leaf, "descriptor_hash": o.descriptor_hash, "content_digest": o.content_digest,
            "byte_length": o.byte_length, "vhashes": list(o.vhashes), "proof": c.tree.proof(leaf)}


def check_opening_v2(root: bytes, num_steps: int, opening: dict) -> bool:
    digest = leaf_v2(opening["leaf"], opening["descriptor_hash"], opening["content_digest"],
                     opening["byte_length"], opening["vhashes"])
    return verify_proof(root, digest, opening["leaf"], num_leaves(num_steps), opening["proof"])


VAE_FACTOR = 8  # SD1.x / SDXL: image side = 8 x latent side


def job_layout(job: dict) -> dict:
    """Evidence layout fixed by the job descriptor: every state is float32 of job["shape"], the image
    is uint8 job["image_shape"] (default (8h, 8w, 3), the SD VAE factor). The client posts these descriptor hashes and blob counts on chain; verifier
    and arbiter require them before using any delivered object (a cheaper lower-resolution
    trajectory is internally consistent but has other descriptors)."""
    shape = tuple(int(d) for d in job["shape"])
    if len(shape) != 4:
        raise ValueError("job.shape must be (batch, channels, h, w)")
    image = tuple(int(d) for d in job["image_shape"]) if "image_shape" in job else         (VAE_FACTOR * shape[2], VAE_FACTOR * shape[3], 3)
    return {"state_shape": shape, "image_shape": image,
            "state_desc": descriptor_hash("latent", "float32", shape),
            "image_desc": descriptor_hash("image", "uint8", image),
            "state_blobs": num_blobs(payload_len(shape, "float32")),
            "image_blobs": num_blobs(payload_len(image, "uint8"))}


def decode_evidence(opening: dict, blobs: list[bytes], job: dict | None = None) -> np.ndarray:
    """Verifier side: decode the blobs fetched by versioned hash and check them against the opening
    (the content digest is bound by the Merkle root, so a substituted blob is rejected here). With
    `job`, the object must also have the layout the job descriptor fixes. Raises ValueError (incl.
    vgen.blob.BlobDecodeError) on any mismatch; callers report it as a malformed object."""
    if job is not None:
        lay = job_layout(job)
        is_image = opening["leaf"] == int(job["num_steps"]) + 2
        want = lay["image_desc"] if is_image else lay["state_desc"]
        if opening["descriptor_hash"] != want:
            raise ValueError("descriptor does not match the job's layout")
        if len(opening["vhashes"]) != (lay["image_blobs"] if is_image else lay["state_blobs"]):
            raise ValueError("blob count does not match the job's layout")
    meta, arr = decode_object(blobs)
    if meta["leaf"] != opening["leaf"]:
        raise ValueError("blob header names another leaf")
    if meta["content_digest"] != opening["content_digest"] or meta["byte_length"] != opening["byte_length"]:
        raise ValueError("decoded content does not match the committed leaf")
    if descriptor_hash(meta["kind"], meta["dtype"], meta["shape"]) != opening["descriptor_hash"]:
        raise ValueError("decoded descriptor does not match the committed leaf")
    if job is not None:
        lay = job_layout(job)
        want_shape = lay["image_shape"] if opening["leaf"] == int(job["num_steps"]) + 2 else lay["state_shape"]
        if tuple(arr.shape) != tuple(want_shape):
            raise ValueError("decoded shape does not match the job")
    return arr
