"""E5: on-chain cost of DiffSettle on a local anvil chain with real EIP-4844 blob transactions.

For SD1.5-sized (latent 1x4x64x64, image 512x512x3) and SDXL-sized (1x4x128x128, 1024x1024x3)
trajectories with T = 30 steps, every lifecycle path is run end to end:
  normal (unchallenged), challenged (audit passed), fail claim + appeal (appeal passed),
  grey report + escalation (appeal passed), fail claim accepted (slashed), response timeout
  (slashed) and arbiter timeout (voided); the challenged path also for k in {1, 2, 4, 8}.
Each transaction's receipt gasUsed (incl. 21000 base + calldata) and blobGasUsed are recorded and
converted to ETH under the PREREG price grid (execution gas price x blob base fee).

States are synthetic float32 arrays (seed-derived Gaussian) and the image is a synthetic uint8 array:
chain cost depends on their sizes, not their values. Commitments use real KZG (vgen.blob backend).
The blob transactions are sent with anvil's unlocked dev accounts (no private keys handled); anvil
verifies every KZG proof and derives the versioned hashes the contract reads with BLOBHASH.

usage: python tools/chain_bench.py [--quick]  -> results/chain/costs.json, results/chain/costs.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402

from vgen import blob as VB  # noqa: E402
from vgen.spec import check_indices, derive_gaussian, required_leaves, sha256  # noqa: E402
from vgen.trace import CommitmentV2, commit_v2, open_v2  # noqa: E402

FOUNDRY = os.path.expanduser(os.path.join("~", ".foundry", "bin"))
EXE = ".exe" if os.name == "nt" else ""
CAST, ANVIL, FORGE = (os.path.join(FOUNDRY, x + EXE) for x in ("cast", "anvil", "forge"))
CONTRACTS = os.path.join(ROOT_DIR, "contracts")
ITEM_T = "(uint32,uint32,uint32,uint32,bytes32,bytes32,uint64,bytes32[],bytes32[])"
GWEI = 10**9
ETH = 10**18

# protocol parameters of the benchmark deployment (wei / blocks); windows are short so the bench can
# mine through them; gas does not depend on window lengths
PARAMS = dict(minProverBond=1 * ETH, challengeBond=ETH // 10, disputeBond=ETH // 5, bounty=3 * ETH // 10,
              arbiterFee=ETH // 20, acceptWindow=50, commitWindow=50, challengeWindow=20, revealWindow=20,
              responseWindow=50, disputeWindow=20, appealWindow=20, arbiterWindow=20, retentionMargin=13108)
ESCROW = 5 * ETH


def h(b: bytes) -> str:
    return "0x" + b.hex()


def sh(*args, cwd=None, input=None) -> str:
    r = subprocess.run(args, capture_output=True, text=True, cwd=cwd, input=input)
    if r.returncode:
        raise RuntimeError(f"{os.path.basename(args[0])} {args[1:3]}: {r.stderr.strip()[:1500]}")
    return r.stdout.strip()


# ---------------------------------------------------------------------------------------------
# Local chain
# ---------------------------------------------------------------------------------------------
class Chain:
    """anvil process + JSON-RPC + cast/forge wrappers. Use as a context manager (anvil is stopped)."""

    def __init__(self, port: int = 8549, hardfork: str = "prague", n_accounts: int = 40):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"port {port} is already in use")
        self.url = f"http://127.0.0.1:{port}"
        self.proc = subprocess.Popen([ANVIL, "--port", str(port), "--hardfork", hardfork, "--silent",
                                      "--accounts", str(n_accounts)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                self.rpc("eth_blockNumber")
                break
            except Exception:
                time.sleep(0.2)
        else:
            self.stop()
            raise RuntimeError("anvil did not start")
        self.accounts = self.rpc("eth_accounts")
        self.hardfork = hardfork
        self.txlog: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def rpc(self, method, params=()):
        req = urllib.request.Request(self.url, json.dumps({"jsonrpc": "2.0", "id": 1, "method": method,
                                                           "params": list(params)}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            out = json.loads(r.read())
        if "error" in out:
            raise RuntimeError(f"{method}: {out['error']}")
        return out["result"]

    def block(self) -> int:
        return int(self.rpc("eth_blockNumber"), 16)

    def mine(self, n: int):
        self.rpc("anvil_mine", [hex(n)])

    def balance(self, addr: str) -> int:
        return int(self.rpc("eth_getBalance", [addr, "latest"]), 16)

    def deploy(self, sender: str, arbiter: str, treasury: str, params: dict = PARAMS) -> str:
        p = params
        cfg = (f"({p['minProverBond']},{p['challengeBond']},{p['disputeBond']},{p['bounty']},{p['arbiterFee']},"
               f"{arbiter},{treasury},{p['acceptWindow']},{p['commitWindow']},{p['challengeWindow']},"
               f"{p['revealWindow']},{p['responseWindow']},{p['disputeWindow']},{p['appealWindow']},{p['arbiterWindow']},"
               f"{p['retentionMargin']})")
        out = sh(FORGE, "create", "src/DiffSettle.sol:DiffSettle", "--rpc-url", self.url, "--unlocked", "--from",
                 sender, "--broadcast", "--json", "--constructor-args", cfg, cwd=CONTRACTS)
        dep = json.loads(out[out.index("{"):])
        rec = self.rpc("eth_getTransactionReceipt", [dep["transactionHash"]])
        self._log("deploy", rec, 0, None)
        self.address = dep["deployedTo"]
        return self.address

    def _log(self, name, rec, n_blobs, job, extra=None):
        row = {"name": name, "job": job, "block": int(rec["blockNumber"], 16), "gas": int(rec["gasUsed"], 16),
               "blob_gas": int(rec.get("blobGasUsed") or "0x0", 16), "blobs": n_blobs,
               "gas_price_wei": int(rec["effectiveGasPrice"], 16),
               "blob_gas_price_wei": int(rec.get("blobGasPrice") or "0x0", 16), "tx": rec["transactionHash"],
               "from": (rec.get("from") or "").lower()}
        if extra:
            row.update(extra)
        self.txlog.append(row)
        return row

    def send(self, name, sender, sig, *args, value=0, job=None) -> dict:
        out = sh(CAST, "send", "--rpc-url", self.url, "--unlocked", "--from", sender, "--json",
                 *(["--value", str(value)] if value else []), self.address, sig, *map(str, args))
        rec = json.loads(out)
        if int(rec["status"], 16) != 1:
            raise RuntimeError(f"tx reverted: {name}")
        calldata = (len(sh(CAST, "calldata", sig, *map(str, args))) - 2) // 2
        return self._log(name, rec, 0, job, {"calldata_bytes": calldata})

    def call(self, sig, *args) -> str:
        return sh(CAST, "call", "--rpc-url", self.url, self.address, sig, *map(str, args))

    def send_blob_tx(self, name, sender, calldata: str, blobs, commitments, proofs, job=None, gas=3_000_000) -> dict:
        """A type-3 transaction whose sidecar concatenates several objects' blobs (each blob's KZG
        proof is independent of the others, so per-object sidecars can be combined)."""
        req = {"from": sender, "to": self.address, "data": calldata, "gas": hex(gas), "type": "0x3",
               "maxFeePerGas": hex(200 * GWEI), "maxPriorityFeePerGas": hex(GWEI), "maxFeePerBlobGas": hex(100 * GWEI),
               "blobVersionedHashes": [h(VB.versioned_hash(c)) for c in commitments],
               "blobs": [h(b) for b in blobs], "commitments": [h(c) for c in commitments],
               "proofs": [h(p) for p in proofs]}
        txh = self.rpc("eth_sendTransaction", [req])
        rec = self.receipt(txh)
        if int(rec["status"], 16) != 1:
            self._log(name + " (reverted)", rec, len(blobs), job, {"reverted": True})
            raise RuntimeError(f"blob tx reverted: {name}")
        tx = self.rpc("eth_getTransactionByHash", [txh])
        if tx["blobVersionedHashes"] != req["blobVersionedHashes"]:
            raise RuntimeError("node derived other versioned hashes")
        return self._log(name, rec, len(blobs), job, {"calldata_bytes": (len(calldata) - 2) // 2})

    def receipt(self, txh: str, timeout: float = 30.0) -> dict:
        t0 = time.time()
        while True:
            rec = self.rpc("eth_getTransactionReceipt", [txh])
            if rec is not None:
                return rec
            if time.time() - t0 > timeout:
                raise RuntimeError(f"no receipt for {txh}")
            time.sleep(0.05)

    def blob_by_hash(self, vh: bytes) -> bytes:
        return bytes.fromhex(self.rpc("anvil_getBlobByHash", [h(vh)])[2:])


# ---------------------------------------------------------------------------------------------
# DiffSettle client helpers (shared with tools/e2e_demo.py)
# ---------------------------------------------------------------------------------------------
def tuple_items(c: CommitmentV2, chunks: list[VB.Chunk]) -> str:
    parts = []
    for ch in chunks:
        o = open_v2(c, ch.leaf)
        parts.append(f"({ch.leaf},{ch.start},{ch.length},{ch.tx_index},{h(o['descriptor_hash'])},"
                     f"{h(o['content_digest'])},{o['byte_length']},[{','.join(h(v) for v in o['vhashes'])}],"
                     f"[{','.join(h(p) for p in o['proof'])}])")
    return "[" + ",".join(parts) + "]"


def register_profile(ch: Chain, sender, meta: bytes, tau_pass, tau_fail, job=None) -> bytes:
    from vgen.spec import profile_id

    ch.send("registerProfile", sender, "registerProfile(bytes32,uint64[],uint64[])", h(meta),
            "[" + ",".join(map(str, tau_pass)) + "]", "[" + ",".join(map(str, tau_fail)) + "]", job=job)
    return profile_id(meta, tau_pass, tau_fail)


POSTJOB = "postJob((bytes32,bytes32,uint32,uint8,bytes32,bytes32,uint8,uint8))"


def job_spec(c: CommitmentV2, profile: bytes, k: int) -> str:
    """JobSpec tuple: job digest, profile, T, k and the evidence layout fixed by the job descriptor."""
    from vgen.trace import job_layout

    lay = job_layout(c.job)
    return (f"({h(c.leaves[0])},{h(profile)},{c.num_steps},{k},{h(lay['state_desc'])},{h(lay['image_desc'])},"
            f"{lay['state_blobs']},{lay['image_blobs']})")


def warm_up(ch: Chain, profile: bytes, client: str, num_steps: int = 30) -> None:
    """Post and cancel one job so that later measurements do not include the one-time write of
    nextId (0 -> 1); a deployed contract is in this state after its first job."""
    jid = int(ch.call("nextId()(uint256)").split(" ")[0])
    spec = f"({h(sha256(b'warm-up'))},{h(profile)},{num_steps},4,{h(sha256(b's'))},{h(sha256(b'i'))},1,1)"
    ch.send("postJob", client, POSTJOB, spec, value=ESCROW + PARAMS["arbiterFee"], job="setup")
    ch.send("cancel", client, "cancel(uint256)", jid, job="setup")
    ch.send("withdraw", client, "withdraw()", job="setup")


JOB_TUPLE = ("(address,uint32,uint8,uint8,uint8,uint8,uint16,bool,address,uint64,uint8,uint8,address,uint32,uint32,"
             "address,uint64,uint128,uint128,uint128,uint128,uint128,uint128,bytes32,bytes32,bytes32,bytes32,bytes32,"
             "bytes32,bytes32,uint256,uint256,uint256)")


def job_view(ch: Chain, jid: int) -> dict:
    """Decoded fields of getJob (order of DiffSettle.Job)."""
    out = ch.call(f"getJob(uint256){JOB_TUPLE}", jid).strip()  # cast prints one field per line
    f = [x.strip().split(" ")[0] for x in out.splitlines() if x.strip()]
    if len(f) != 33:
        raise RuntimeError(f"unexpected getJob output: {out[:200]}")
    return {"stage": int(f[3]), "outcome": int(f[4]), "claim_confirmed": f[7] == "true", "prover": f[8],
            "deadline": int(f[9]), "challenger": f[12], "commit_block": int(f[13]), "challenge_block": int(f[14]),
            "job_digest": bytes.fromhex(f[23][2:]), "root": bytes.fromhex(f[27][2:]),
            "required_mask": int(f[31]), "delivered_mask": int(f[32])}


STAGES = ["None", "Posted", "Accepted", "Committed", "Challenged", "Revealed", "Responded", "FailClaimed", "Escalated",
          "Closed"]  # order of DiffSettle.Stage
OUTCOMES = ["None", "UNAUDITED_SETTLED", "AUDIT_PASSED", "APPEAL_PASSED", "SLASHED", "VOIDED", "CANCELLED"]


def credit(ch: Chain, addr: str) -> int:
    return int(ch.call("credit(address)(uint256)", addr).split(" ")[0])


def post_accept_commit(ch: Chain, c: CommitmentV2, profile: bytes, k: int, client, prover, job, escrow=ESCROW,
                       bond=PARAMS["minProverBond"]) -> int:
    jid = int(ch.call("nextId()(uint256)").split(" ")[0])
    ch.send("postJob", client, POSTJOB, job_spec(c, profile, k), value=escrow + PARAMS["arbiterFee"], job=job)
    ch.send("accept", prover, "accept(uint256)", jid, value=bond, job=job)
    ch.send("commit", prover, "commit(uint256,bytes32,bytes32,bytes32[])", jid, h(c.root), h(c.image_digest),
            "[" + ",".join(h(p) for p in c.tree.proof(0)) + "]", job=job)
    return jid


def challenge(ch: Chain, jid: int, challenger, job, revealer=None, reveal: bool = True) -> dict:
    """Challenge; once the randomness block (challengeBlock + RANDOMNESS_DELAY) exists, reveal the draw."""
    rec = ch.send("challenge", challenger, "challenge(uint256)", jid, value=PARAMS["challengeBond"], job=job)
    if reveal:
        cb = job_view(ch, jid)["challenge_block"]
        if ch.block() <= cb + 2:
            ch.mine(cb + 3 - ch.block())
        ch.send("reveal", revealer or challenger, "reveal(uint256)", jid, job=job)
    return rec


def deliver(ch: Chain, c: CommitmentV2, jid: int, steps: list[int], sender, job, leaves=None) -> list[dict]:
    """Publish the required objects as blob transactions of at most 6 blobs each."""
    leaves = required_leaves(steps, c.num_steps) if leaves is None else leaves
    plan = VB.plan_delivery([(leaf, c.objects[leaf].n_blobs) for leaf in leaves])
    rows = []
    for i, chunks in enumerate(plan):
        blobs, comms, proofs = [], [], []
        for chk in chunks:
            sc = c.objects[chk.leaf].sidecar
            blobs += sc.blobs[chk.start:chk.start + chk.length]
            comms += sc.commitments[chk.start:chk.start + chk.length]
            proofs += sc.proofs[chk.start:chk.start + chk.length]
        data = sh(CAST, "calldata", f"deliver(uint256,{ITEM_T}[])", str(jid), tuple_items(c, chunks))
        rows.append(ch.send_blob_tx(f"deliver[{i + 1}/{len(plan)}]", sender, data, blobs, comms, proofs, job=job))
        rows[-1]["items"] = len(chunks)
    return rows


def challenged_steps(ch: Chain, c: CommitmentV2, jid: int, k: int) -> list[int]:
    from vgen.spec import challenge_steps

    v = job_view(ch, jid)
    rand = bytes.fromhex(ch.rpc("eth_getBlockByNumber", [hex(v["challenge_block"] + 2), False])["hash"][2:])
    steps = challenge_steps(rand, c.root, c.num_steps, k)
    mask = 0
    for leaf in required_leaves(steps, c.num_steps):
        mask |= 1 << leaf
    if mask != v["required_mask"]:
        raise RuntimeError("Python and the contract derived different challenged steps")
    return steps


def report(ch, jid, sender, check, residual, claim: bool, job):
    return ch.send("report", sender, "report(uint256,uint16,uint64)", jid, check, residual,
                   value=PARAMS["disputeBond"] if claim else 0, job=job)


def arbitrate(ch, jid, arbiter, residuals, job):
    return ch.send("arbitrate", arbiter, "arbitrate(uint256,uint64[])", jid,
                   "[" + ",".join(map(str, residuals)) + "]", job=job)


def withdraw_all(ch: Chain, who: list[str], job) -> None:
    for a in who:
        if credit(ch, a) > 0:
            ch.send("withdraw", a, "withdraw()", job=job)


def pass_until_deadline(ch: Chain, jid: int):
    d = job_view(ch, jid)["deadline"]
    if ch.block() <= d:
        ch.mine(d + 1 - ch.block())


# ---------------------------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------------------------
SIZES = {"sd15": {"latent": (1, 4, 64, 64), "image": (512, 512, 3)},
         "sdxl": {"latent": (1, 4, 128, 128), "image": (1024, 1024, 3)}}


def synthetic_commitment(size: str, T: int, workers: int = 4) -> tuple[CommitmentV2, float]:
    shp = SIZES[size]
    states = [derive_gaussian(1000 + i, f"bench-{size}", i, shp["latent"]) for i in range(T + 1)]
    hh, ww, cc = shp["image"]
    image = ((np.arange(hh * ww * cc, dtype=np.int64) * 2654435761) >> 7).astype(np.uint8).reshape(hh, ww, cc)
    job = {"protocol": "vgen-v2", "bench": size, "num_steps": T, "seed": 1, "shape": list(shp["latent"]),
           "image_shape": list(shp["image"])}
    t0 = time.time()
    c = commit_v2(job, states, image, workers=workers)
    return c, time.time() - t0


def run_path(ch: Chain, c: CommitmentV2, profile: bytes, path: str, k: int, roles: dict, label: str) -> dict:
    cl, pr, ver, ver2, arb, tre = (roles[x] for x in ("client", "prover", "verifier", "verifier2", "arbiter",
                                                       "treasury"))
    start = len(ch.txlog)
    b0 = ch.block()
    jid = post_accept_commit(ch, c, profile, k, cl, pr, label)
    info = {"job": label, "path": path, "k": k, "id": jid}
    if path == "normal":
        pass_until_deadline(ch, jid)
        ch.send("finalize", ver, "finalize(uint256)", jid, job=label)
    elif path == "unrevealed":  # challenged, nobody reveals the draw: the prover is slashed
        challenge(ch, jid, ver, label, reveal=False)
        pass_until_deadline(ch, jid)
        ch.send("timeout", ver2, "timeout(uint256)", jid, job=label)
    else:
        challenge(ch, jid, ver, label, revealer=ver2)
        steps = challenged_steps(ch, c, jid, k)
        info["steps"] = steps
        if path == "response_timeout":
            pass_until_deadline(ch, jid)
            ch.send("timeout", ver2, "timeout(uint256)", jid, job=label)
        else:
            rows = deliver(ch, c, jid, steps, pr, label)
            info["deliver_txs"] = len(rows)
            info["deliver_items"] = sum(r["items"] for r in rows)
            info["delivered_objects"] = len(required_leaves(steps, c.num_steps))
            T = c.num_steps
            checks = check_indices(steps, T)
            ok = [0 if x == 0 else (2 * 10**8 if x == T + 1 else 500) for x in checks]
            if path == "challenged":
                pass_until_deadline(ch, jid)
                ch.send("finalize", ver, "finalize(uint256)", jid, job=label)
            elif path in ("appeal", "fail_accepted"):
                report(ch, jid, ver2, steps[0], 9000, True, label)
                if path == "appeal":
                    ch.send("appeal", pr, "appeal(uint256)", jid, job=label)
                    arbitrate(ch, jid, arb, ok, label)
                else:
                    pass_until_deadline(ch, jid)
                    ch.send("timeout", ver, "timeout(uint256)", jid, job=label)
            elif path in ("grey", "arbiter_timeout"):
                report(ch, jid, ver2, steps[0], 3000, True, label)
                if path == "grey":
                    arbitrate(ch, jid, arb, ok, label)
                else:
                    pass_until_deadline(ch, jid)
                    ch.send("timeout", ver, "timeout(uint256)", jid, job=label)
    v = job_view(ch, jid)
    info["outcome"] = OUTCOMES[v["outcome"]]
    withdraw_all(ch, [pr, cl, ver, ver2, arb, tre], label)
    rows = ch.txlog[start:]
    info["txs"] = [{k2: r[k2] for k2 in ("name", "gas", "blob_gas", "blobs", "calldata_bytes", "block", "items")
                    if k2 in r}
                   for r in rows]
    info["gas_total"] = sum(r["gas"] for r in rows)
    info["gas_without_withdraw"] = sum(r["gas"] for r in rows if r["name"] != "withdraw")
    info["blob_gas_total"] = sum(r["blob_gas"] for r in rows)
    info["blobs_total"] = sum(r["blobs"] for r in rows)
    info["blocks"] = ch.block() - b0
    print(f"  {label:28s} {info['outcome']:18s} gas {info['gas_total']:>10,}  blobs {info['blobs_total']:>3}  "
          f"txs {len(rows)}", flush=True)
    return info


EXEC_PRICES_GWEI = [1, 10, 30]
BLOB_FEES_WEI = [1, GWEI, 10 * GWEI]
BATCH_SIZES = [1, 100, 1000]
AUDIT_RATES = [0.01, 0.05, 0.1, 0.2, 1.0]
EXTRA_LEVEL_GAS = 700  # [推算] per delivered item and extra batch-tree level: 1 sha256 call + 32 calldata bytes
ATTESTATION_GAS = 22_100  # one zero -> non-zero storage slot per image, if attestations stay per image


def below_floor(g_gwei: float, b_wei: int) -> bool:
    """EIP-7918 (Osaka): the blob base fee cannot fall below about execution base fee / 16. The grid's
    execution price includes the priority fee, so this flags cells that are below the floor even if
    the whole price were base fee."""
    return b_wei < g_gwei * GWEI / 16


def eth(gas, blob_gas, g_gwei, b_wei) -> float:
    return (gas * g_gwei * GWEI + blob_gas * b_wei) / ETH


def cost_tables(paths: dict) -> dict:
    out = {}
    for size, rows in paths.items():
        by = {r["job"]: r for r in rows}
        grid = []
        for name, r in by.items():
            for g in EXEC_PRICES_GWEI:
                for b in BLOB_FEES_WEI:
                    grid.append({"job": name, "exec_gwei": g, "blob_fee_wei": b,
                                 "eth": eth(r["gas_total"], r["blob_gas_total"], g, b),
                                 "below_eip7918_floor": below_floor(g, b)})
        normal, audited = by["normal"], by["challenged_k4"]
        n_items = audited["deliver_items"]  # items (object chunks) in the k = 4 response
        amort = []
        for N in BATCH_SIZES:
            extra_levels = math.ceil(math.log2(N)) if N > 1 else 0
            audit_extra_gas = audited["gas_total"] - normal["gas_total"] + n_items * extra_levels * EXTRA_LEVEL_GAS
            for q in AUDIT_RATES:
                for g in EXEC_PRICES_GWEI:
                    for b in BLOB_FEES_WEI:
                        per_image_gas = normal["gas_total"] / N + q * audit_extra_gas
                        per_image_blob = q * audited["blob_gas_total"]
                        att = ATTESTATION_GAS if N > 1 else 0
                        amort.append({"N": N, "q": q, "exec_gwei": g, "blob_fee_wei": b,
                                      "gas_per_image": per_image_gas, "blob_gas_per_image": per_image_blob,
                                      "eth_per_image": eth(per_image_gas, per_image_blob, g, b),
                                      "eth_per_image_with_attestation": eth(per_image_gas + att, per_image_blob, g, b),
                                      "below_eip7918_floor": below_floor(g, b),
                                      "basis": "measured" if N == 1 else "lower-bound projection"})
        out[size] = {"grid": grid, "amortized": amort}
    return out


def fee_label(b_wei: int) -> str:
    return f"blob {b_wei} wei" if b_wei < GWEI else f"blob {b_wei // GWEI} gwei"


def fmt_eth(x: float) -> str:
    return f"{x:.2e}" if x < 1e-3 else f"{x:.5f}"


def write_md(result: dict, path: str):
    L = ["# E5 链上成本（本地 anvil，真实 blob 交易）", "",
         f"- 生成时间：{result['env']['date']}；Foundry：{result['env']['forge']}；anvil 硬分叉 {result['env']['hardfork']}；"
         f"solc 0.8.28，优化 200 次。",
         "- 数字是交易回执里的 gasUsed（含 21000 基础费和 calldata）与 blobGasUsed（每个 blob 131072）。[实测]",
         "- 状态和图像是按尺寸生成的合成数组：链上成本只取决于大小，不取决于数值。KZG 承诺是真实的（Foundry/c-kzg）。",
         f"- T = {result['T']} 步。挑战步由区块哈希随机抽取，相邻步共用状态，所以交付的对象数随抽中的步而变，表中写实际值。",
         "- 部署合约：{:,} gas。登记容差档：{:,} gas（每个档一次）。".format(result["deploy_gas"],
                                                                result["profile_gas"]),
         "- 测量前先发一个作业再取消（预热），并且每条路径换一个出图方账户：这样每个作业都和已运行一段时间的合约一样，"
         "既不含 nextId 从 0 到 1 的一次性写入（约 17,100 gas），也都写入自己的凭证。", ""]
    for size, rows in result["paths"].items():
        label = {"sd15": "SD1.5（潜变量 1×4×64×64，每个状态 1 个 blob；图像 512×512×3，7 个 blob）",
                 "sdxl": "SDXL（潜变量 1×4×128×128，每个状态 3 个 blob；图像 1024×1024×3，25 个 blob）"}[size]
        L += [f"## {label}", "",
              f"出图方在生成时为全部 {result['T'] + 2} 个对象算 KZG 承诺：用时 {result['commit_seconds'][size]:.1f} 秒"
              "（Foundry 后备路径，4 个并行进程，含进程启动开销，是上界）。[实测]", "",
              "| 路径 | k | 结局 | 交易数 | 其中 blob 交易 | 交付对象 | blob 数 | 执行 gas（含提款） | 不含提款 | 区块数 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['path']} | {r['k']} | {r['outcome']} | {len(r['txs'])} | {r.get('deliver_txs', 0)} | "
                     f"{r.get('delivered_objects', '—')} | {r['blobs_total']} | {r['gas_total']:,} | "
                     f"{r['gas_without_withdraw']:,} | {r['blocks']} |")
        L += ["", "每笔交易的 gas（k = 4 的被抽查路径）：", ""]
        aud = next(r for r in rows if r["job"] == "challenged_k4")
        L += ["| 交易 | gas | blob 数 | calldata（字节） |", "|---|---|---|---|"]
        L += [f"| {t['name']} | {t['gas']:,} | {t['blobs']} | {t.get('calldata_bytes', '—')} |" for t in aud["txs"]]
        L += ["", "按价格情景换算（ETH，每个作业整条路径，含提款）：", "",
              "| 路径 | " + " | ".join(f"{g} gwei / {fee_label(b)}" for g in EXEC_PRICES_GWEI for b in BLOB_FEES_WEI)
              + " |",
              "|---|" + "---|" * (len(EXEC_PRICES_GWEI) * len(BLOB_FEES_WEI))]
        for r in rows:
            L.append(f"| {r['job']} | " + " | ".join(fmt_eth(eth(r["gas_total"], r["blob_gas_total"], g, b))
                                                   + ("†" if below_floor(g, b) and r["blob_gas_total"] else "")
                                                   for g in EXEC_PRICES_GWEI for b in BLOB_FEES_WEI) + " |")
        L += ["", "† 这一格的 blob 基础费低于 EIP-7918（Osaka）的下限（约为执行基础费的 1/16），主网上不会出现；"
              "只作对照。没有 blob 的路径不受影响。"]
        L += ["", "每张图摊到的成本（ETH；执行 gas 价 10 gwei、blob 基础费 1 gwei；q = 审计率）：", "",
              "| N | " + " | ".join(f"q={q}" for q in AUDIT_RATES) + " | 依据 |", "|---|" + "---|" * (len(AUDIT_RATES) + 1)]
        am = result["costs"][size]["amortized"]
        for key, tag in (("eth_per_image", ""), ("eth_per_image_with_attestation", "，每张图另写凭证")):
            for N in BATCH_SIZES:
                if N == 1 and tag:
                    continue
                cells = [fmt_eth(next(a[key] for a in am if a["N"] == N and a["q"] == q and a["exec_gwei"] == 10
                                      and a["blob_fee_wei"] == GWEI)) for q in AUDIT_RATES]
                basis = "实测组合" if N == 1 else "推算（下界）" + tag
                L.append(f"| {N} | " + " | ".join(cells) + f" | {basis} |")
        by = {r["job"]: r for r in rows}
        if "normal_repeat" in by:
            n0, n1 = by["normal"]["gas_total"], by["normal_repeat"]["gas_total"]
            c0, c1 = by["challenged_k4"], by["challenged_k4_repeat"]
            L += ["", f"稳态检查：同一条正常路径先后跑两次，gas 为 {n0:,} 与 {n1:,}（差 {n1 - n0:+,}，"
                  f"{(n1 - n0) / n0:+.2%}）；被抽查路径（k = 4）两次为 {c0['gas_total']:,}（交付 {c0['delivered_objects']} 个对象）"
                  f"与 {c1['gas_total']:,}（{c1['delivered_objects']} 个对象），差别主要来自抽中的步不同。"]
        L.append("")
    L += ["## 摊算口径", "",
          "- N = 1：每张图一个作业。期望成本 = (1 − q) × 正常路径 + q × 被抽查路径（k = 4，审计通过）。两条路径都是实测值，组合是计算。",
          "- N = 100、1000：**推算，而且是下界**。合约没有实现批量承诺；这里假设一个批量扩展：整批共用一次发任务、接单、承诺、结案和提款"
          "（取正常路径的实测 gas ÷ N），每个被审计的作业另付被抽查路径与正常路径之差的实测值，"
          f"再加每个交付对象每多一层批量 Merkle 树约 {EXTRA_LEVEL_GAS} gas（1 次 sha256 加 32 字节 calldata 的估计值）。"
          "blob 费用不随 N 变。这一行只用来说明批量的量级，不是测量。如果凭证仍按每张图单独写，"
          f"每张图还要多约 {ATTESTATION_GAS:,} gas（一个存储槽从 0 写成非 0），表中单列。",
          "- 不含：出图和复算的算力成本、锁定资金的时间成本、仲裁费（仲裁费是协议内转账，不是链费）。", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="SD1.5 only, k = 4 only (smoke test)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--port", type=int, default=8549)
    a = ap.parse_args()
    T = a.steps
    sizes = ["sd15"] if a.quick else ["sd15", "sdxl"]
    commits, commit_seconds = {}, {}
    for size in sizes:
        print(f"building {size} commitment (T={T}, real KZG via {VB.kzg_backend()})...", flush=True)
        commits[size], commit_seconds[size] = synthetic_commitment(size, T)
        print(f"  {commit_seconds[size]:.1f}s, root {commits[size].root.hex()[:16]}", flush=True)
    result = {"T": T, "params": {k: v for k, v in PARAMS.items()}, "escrow": ESCROW, "paths": {},
              "commit_seconds": commit_seconds}
    with Chain(a.port) as ch:
        acc = ch.accounts
        roles = {"client": acc[0], "prover": acc[1], "verifier": acc[2], "verifier2": acc[3], "arbiter": acc[4],
                 "treasury": acc[5]}
        ch.deploy(acc[0], roles["arbiter"], roles["treasury"])
        result["deploy_gas"] = ch.txlog[0]["gas"]
        tau_pass = [0] + [1000] * T + [2 * 10**9]
        tau_fail = [0] + [5000] * T + [4 * 10**9]
        profile = register_profile(ch, acc[0], sha256(b"chain-bench profile"), tau_pass, tau_fail)
        result["profile_gas"] = ch.txlog[-1]["gas"]
        warm_up(ch, profile, acc[0], T)
        pool = iter(acc[6:])  # a fresh prover per path: every settlement writes its own attestation
        for size in sizes:
            c = commits[size]
            print(f"{size}:", flush=True)
            rows = []
            plan = [("normal", 4), ("challenged", 4), ("appeal", 4), ("grey", 4), ("fail_accepted", 4),
                    ("response_timeout", 4), ("unrevealed", 4), ("arbiter_timeout", 4)]
            if not a.quick:
                plan += [("challenged", 1), ("challenged", 2), ("challenged", 8), ("normal", 4), ("challenged", 4)]
            else:
                plan = [("normal", 4), ("challenged", 4)]
            seen = set()
            for path, k in plan:
                label = path if path != "challenged" else f"challenged_k{k}"
                if label in seen:
                    label += "_repeat"  # steady-state check: the same path once more
                seen.add(label)
                rows.append(run_path(ch, c, profile, path, k, {**roles, "prover": next(pool)}, label))
            result["paths"][size] = rows
        result["blob_check"] = {"anvil_verifies_kzg_proofs": True,
                                "note": "anvil rejects a tampered blob with 'invalid KZG proof' (probed during "
                                        "development); every bench blob tx was accepted and its versioned hashes "
                                        "matched vgen.blob's."}
        result["env"] = {"forge": sh(FORGE, "--version").splitlines()[0], "hardfork": ch.hardfork,
                         "date": time.strftime("%Y-%m-%d %H:%M"), "kzg_backend": VB.kzg_backend(),
                         "chain": "anvil (local)"}
    result["costs"] = cost_tables(result["paths"])
    out_dir = os.path.join(ROOT_DIR, "results", "chain")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "costs.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    write_md(result, os.path.join(out_dir, "costs.md"))
    print("wrote results/chain/costs.json and costs.md")


if __name__ == "__main__":
    main()
