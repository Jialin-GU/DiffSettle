"""E8: end-to-end DiffSettle demo on a local anvil chain with real diffusion on the CPU.

Three jobs run through the whole lifecycle with real EIP-4844 blob transactions:
  A honest prover                                   -> challenged, audit passed, paid
  B skip-step prover (network only on steps 1, 4, 7; -> challenged, fail claim, not appealed,
    the other 5 steps reuse the previous eps)          slashed
  C honest prover, verifier with a noisy setup      -> grey report, escalated to the reference
    (its recomputed eps is perturbed by a relative      arbiter, which re-checks every challenged
    amount sqrt(tau_pass * tau_fail), i.e. inside       check with the reference configuration
    the grey band) -- a SIMULATED verifier deviation    -> appeal passed, paid
Model: SD1.5 from the local read-only cache, 128 px, 8 Euler-ancestral steps, CFG 7.5, fp32 on CPU
(falls back to vgen.models tiny models only if free RAM stays below 8 GB, and says so).

Tolerance profile (fixed before the demo jobs run): per step tau_pass = 3 x the largest residual of a
small calibration (2 prompts x 2 benign CPU variants: 2 threads, classic attention), tau_fail =
2 x tau_pass (the three-state rule of PREREG E7); x_T check exact (0 / 0); image check tau_pass =
max(3 x calibration max, 1 grey level), tau_fail = 2 x tau_pass.

The verifier fetches the evidence blobs from the node by versioned hash (anvil_getBlobByHash),
checks every opening against the root stored on chain, decodes the states and re-runs the
challenged steps with vgen.engine.check_step.

usage: python tools/e2e_demo.py [--tiny] [--max-wait-min 20]   -> results/e2e/
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the local GPU belongs to another project
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)

import chain_bench as cb  # noqa: E402
from vgen import engine as E  # noqa: E402
from vgen import models as Mo  # noqa: E402
from vgen.spec import (UINT64_MAX, check_for_leaf, check_indices, classify, job_digest, required_leaves,  # noqa: E402
                       scale_residual, sha256)
from vgen.trace import check_opening_v2, commit_v2, decode_evidence, open_v2  # noqa: E402

OUT = os.path.join(ROOT_DIR, "results", "e2e")
CAL_PROMPTS = ["a wooden chair in an empty room, soft daylight", "a bowl of oranges on a blue tablecloth"]
JOBS = {"A_honest": "a lighthouse on a cliff at sunset, oil painting",
        "B_skip_cheat": "a red bicycle leaning against a brick wall",
        "C_grey_appeal": "a snowy mountain village at night, warm windows",
        "D_lowres_cheat": "a paper boat on a puddle, macro photograph"}
EXPECTED = {"A_honest": "AUDIT_PASSED", "B_skip_cheat": "SLASHED", "C_grey_appeal": "APPEAL_PASSED",
            "D_lowres_cheat": "SLASHED"}
T, K, RES, GUIDANCE = 8, 4, 128, 7.5
SKIP_COMPUTED = (1, 4, 7)  # the cheater runs the network only on these steps
R = E.ComputeSettings(dtype="float32", attn="sdpa", cfg_batched=True, threads=4)  # prover + reference arbiter
VERIFIER = dataclasses.replace(R, attn="classic")  # a different benign configuration
CAL_VARIANTS = {"threads2": dataclasses.replace(R, threads=2), "attn_classic": VERIFIER}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def wait_for_memory(need_gb: float, max_wait_min: float) -> tuple[bool, float]:
    t0 = time.time()
    while True:
        avail = psutil.virtual_memory().available / 2**30
        if avail >= need_gb:
            return True, avail
        if time.time() - t0 > max_wait_min * 60:
            return False, avail
        log(f"waiting for RAM: {avail:.1f} GB free, need {need_gb} GB")
        time.sleep(30)


def seed_of(prompt: str) -> int:
    return int.from_bytes(sha256(("VGEN-e2e|" + prompt).encode())[:4], "big")


class Models:
    def __init__(self, tiny: bool):
        self.tiny = tiny
        texts = CAL_PROMPTS + list(JOBS.values()) + [""]
        if tiny:
            self.unet, self.vae, self.scale = Mo.tiny_unet(0), Mo.tiny_vae(0), Mo.SD15_LATENT_SCALE
            self.cond = {p: Mo.tiny_cond(p) for p in texts}
            self.shape = (1, 4, 8, 8)
            self.image_shape = (16, 16, 3)  # the tiny VAE upsamples by 2
            self.model_id = "vgen.models.tiny_unet(seed=0) + tiny_vae(seed=0)"
        else:
            enc = Mo.encode_sd15(texts)
            self.cond = dict(zip(texts, enc))
            self.unet, self.vae, self.scale = Mo.load_unet(Mo.SD15_DIR), Mo.load_vae(Mo.SD15_DIR), Mo.SD15_LATENT_SCALE
            self.shape = (1, 4, RES // 8, RES // 8)
            self.image_shape = (RES, RES, 3)
            self.model_id = "stable-diffusion-v1-5 @ 451f4fe1 (UNet, VAE, CLIP-L), fp32"
        self.cfg = None

    def den(self, prompt: str, cs: E.ComputeSettings):
        if self.cfg != (cs.dtype, cs.attn):
            E.configure_unet(self.unet, cs)
            self.cfg = (cs.dtype, cs.attn)
        return E.GuidedDenoiser(self.unet, self.cond[prompt], self.cond[""], GUIDANCE, cs)

    def decode(self, latent, threads: int = 4):
        torch.set_num_threads(threads)
        try:
            return Mo.decode(self.vae, latent, self.scale)
        finally:
            torch.set_num_threads(4)


def job_descriptor(m: Models, prompt: str) -> dict:
    return {"protocol": "vgen-v2", "model": m.model_id, "prompt": prompt, "negative": "", "seed": seed_of(prompt),
            "seed_source": "sha256('VGEN-e2e|' + prompt)[:4]", "sampler": "euler_a", "eta": 1.0, "num_steps": T,
            "guidance": GUIDANCE, "shape": list(m.shape), "image_shape": list(m.image_shape),
            "precision": "fp32 / CPU"}


# ---------------------------------------------------------------------------------------------
# Calibration of the tolerance profile (before any demo job)
# ---------------------------------------------------------------------------------------------
def calibrate(m: Models, sched) -> dict:
    per_step = np.zeros(T + 1)
    img_max = 0.0
    rows = []
    for p in CAL_PROMPTS:
        states = E.generate(m.den(p, R), sched, seed_of(p), m.shape)
        ref_img = m.decode(states[-1], 4)
        for name, cs in CAL_VARIANTS.items():
            den = m.den(p, cs)
            for s in range(1, T + 1):
                r = E.check_step(den, sched, seed_of(p), s, states[s - 1], states[s])["rel_eps"]
                per_step[s] = max(per_step[s], r)
                rows.append({"prompt": p, "variant": name, "step": s, "rel_eps": r})
        img_max = max(img_max, E.image_errors(ref_img, m.decode(states[-1], 2))["local_max"])
    tau_pass = [0] + [scale_residual(3 * per_step[s]) for s in range(1, T + 1)] + \
               [scale_residual(max(3 * img_max, 1.0))]
    tau_fail = [0] + [2 * t for t in tau_pass[1:]]
    return {"tau_pass": tau_pass, "tau_fail": tau_fail, "max_rel_eps_per_step": per_step[1:].tolist(),
            "image_local_max": img_max, "rows": rows}


# ---------------------------------------------------------------------------------------------
# Prover, verifier, arbiter
# ---------------------------------------------------------------------------------------------
def prove(m: Models, sched, prompt: str, cheat: bool, lowres: bool = False):
    """cheat: skip-step prover; lowres: generates at half the latent side (a quarter of the UNet cost)
    -- an internally consistent trajectory that does not match the job's layout."""
    den = m.den(prompt, R)
    shape = (1, 4, m.shape[2] // 2, m.shape[3] // 2) if lowres else m.shape
    calls = {"n": 0}
    last = {}

    def eps_fn(s, x):
        if s in SKIP_COMPUTED:
            co = sched.coef(s)
            last["eps"] = den(x, co.t, co.c_in)
            calls["n"] += 1
        return last["eps"]

    t0 = time.time()
    states = E.generate(den, sched, seed_of(prompt), shape, eps_fn=eps_fn if cheat else None)
    image = m.decode(states[-1], 4)
    return states, image, {"seconds": time.time() - t0, "network_steps": calls["n"] if cheat else T}


def fetch_evidence(ch: cb.Chain, jid: int, job: dict, openings: dict, deliver_rows: list[dict]):
    """Verifier side: check the job descriptor against the on-chain job digest; check each opening
    against the on-chain root and the job's layout, check that its blobs were carried by the job's
    delivery transactions, download them by versioned hash and decode. Any failure makes the object
    malformed (reported with residual UINT64_MAX) -- never a silent crash."""
    view = cb.job_view(ch, jid)
    if job_digest(job) != view["job_digest"]:
        raise RuntimeError("job descriptor does not match the on-chain job digest")
    on_chain = set()
    for r in deliver_rows:
        on_chain |= {bytes.fromhex(v[2:]) for v in ch.rpc("eth_getTransactionByHash", [r["tx"]])["blobVersionedHashes"]}
    ev, malformed = {}, {}
    for leaf, o in openings.items():
        try:
            if not check_opening_v2(view["root"], T, o):
                raise ValueError("opening does not match the on-chain root")
            if not set(o["vhashes"]) <= on_chain:
                raise ValueError("blobs were not published in a delivery transaction")
            ev[leaf] = decode_evidence(o, [ch.blob_by_hash(v) for v in o["vhashes"]], job)
        except Exception as ex:  # noqa: BLE001 -- every failure is evidence of a malformed object
            malformed[leaf] = f"{type(ex).__name__}: {ex}"
    return ev, malformed


def checks_using(leaf: int) -> set[int]:
    """Checks that read a given leaf: 0 <- x_T; step s <- states s-1, s; T + 1 <- final latent, image."""
    if leaf == 1:
        return {0, 1}
    if leaf in (T + 1, T + 2):
        return {T, T + 1} if leaf == T + 1 else {T + 1}
    return {leaf - 1, leaf}


def recheck(m: Models, sched, prompt: str, steps, ev: dict, cs: E.ComputeSettings, perturb: float = 0.0,
            malformed: dict | None = None) -> dict:
    """Residuals of every challenged check: 0 = x_T vs seed, s = step s, T + 1 = image (VAE decode).
    A check that reads a malformed object gets residual +inf (UINT64_MAX on chain)."""
    seed = seed_of(prompt)
    bad = set()
    for leaf in (malformed or {}):
        bad |= checks_using(leaf)
    if bad:
        return {c: (float("inf") if c in bad else _single(m, sched, prompt, steps, ev, cs, perturb, c))
                for c in check_indices(steps, T)}
    res = {0: E.check_initial_state(sched, seed, ev[1])}
    den = m.den(prompt, cs)
    rng = np.random.default_rng(int.from_bytes(sha256(b"noisy-verifier" + prompt.encode())[:8], "big"))
    for s in sorted(steps):
        if perturb == 0.0:
            res[s] = E.check_step(den, sched, seed, s, ev[s], ev[s + 1])["rel_eps"]
        else:  # simulated verifier deviation of relative size `perturb[s]`
            co = sched.coef(s)
            eps = den(ev[s], co.t, co.c_in).astype(np.float64)
            d = rng.standard_normal(eps.shape)
            eps_noisy = (eps + perturb[s] * np.linalg.norm(eps) / np.linalg.norm(d) * d).astype(np.float32)
            claim = E.implied_eps(ev[s], ev[s + 1], E.step_noise(sched, seed, s, ev[s].shape), co)
            res[s] = E.rel_l2(eps_noisy, claim)
    img = m.decode(ev[T + 1], cs.threads)
    res[T + 1] = E.image_errors(img, ev[T + 2])["local_max"]
    return res


def _single(m, sched, prompt, steps, ev, cs, perturb, c):
    """Residual of one check whose objects all decoded (used when some other object is malformed)."""
    seed = seed_of(prompt)
    if c == 0:
        return E.check_initial_state(sched, seed, ev[1])
    if c == T + 1:
        return E.image_errors(m.decode(ev[T + 1], cs.threads), ev[T + 2])["local_max"]
    return E.check_step(m.den(prompt, cs), sched, seed, c, ev[c], ev[c + 1])["rel_eps"]


def verdicts(res: dict, prof: dict) -> dict:
    return {c: classify(scale_residual(v), prof["tau_pass"][c], prof["tau_fail"][c]) for c, v in res.items()}


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true", help="use the tiny test models instead of SD1.5")
    ap.add_argument("--max-wait-min", type=float, default=20.0)
    ap.add_argument("--port", type=int, default=8553)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    tiny, mem_note = a.tiny, "运行时指定了 --tiny" if a.tiny else ""
    if not tiny:
        ok, avail = wait_for_memory(8.0, a.max_wait_min)
        mem_note = f"加载时空闲内存 {avail:.1f} GB"
        if not ok:
            tiny = True
            mem_note = f"空闲内存 {a.max_wait_min:g} 分钟内一直低于 8 GB（{avail:.1f} GB），改用小型测试模型"
    log(f"loading models ({'tiny' if tiny else 'SD1.5'}; {mem_note})")
    t0 = time.time()
    m = Models(tiny)
    load_s = time.time() - t0
    sched = E.make_schedule("euler_a", T, eta=1.0)

    log("calibrating the tolerance profile")
    t0 = time.time()
    prof = calibrate(m, sched)
    cal_s = time.time() - t0
    log(f"  tau_pass {prof['tau_pass']}  tau_fail {prof['tau_fail']}")
    grey_rel = {s: math.sqrt(prof["tau_pass"][s] * prof["tau_fail"][s]) / 1e9 for s in range(1, T + 1)}

    result = {"config": {"model": m.model_id, "tiny_fallback": tiny, "memory_note": mem_note, "resolution": RES,
                         "latent_shape": list(m.shape), "steps": T, "k": K, "sampler": "euler_a (eta=1)",
                         "guidance": GUIDANCE, "prover_and_arbiter_settings": R.as_dict(),
                         "verifier_settings": VERIFIER.as_dict(), "skip_cheat_network_steps": list(SKIP_COMPUTED),
                         "grey_perturbation_relative": grey_rel, "chain_params": cb.PARAMS, "escrow_wei": cb.ESCROW,
                         "threads": torch.get_num_threads()},
              "calibration": {k: v for k, v in prof.items() if k != "rows"}, "jobs": {},
              "timing_s": {"model_load": load_s, "calibration": cal_s}}
    with open(os.path.join(out, "calibration_rows.json"), "w", encoding="utf-8") as f:
        json.dump(prof["rows"], f, indent=0)

    with cb.Chain(a.port) as ch:
        acc = ch.accounts
        roles = {"client": acc[0], "prover_honest": acc[1], "verifier": acc[2], "arbiter": acc[4],
                 "treasury": acc[5], "prover_cheat": acc[6]}
        ch.deploy(acc[0], roles["arbiter"], roles["treasury"])
        bal0 = {r: ch.balance(addr) for r, addr in roles.items()}
        first_tx = len(ch.txlog)  # fees are counted from the balance snapshot on (deployment excluded)
        meta = sha256(json.dumps(prof["max_rel_eps_per_step"]).encode())
        profile = cb.register_profile(ch, roles["client"], meta, prof["tau_pass"], prof["tau_fail"], job="setup")
        cb.warm_up(ch, profile, roles["client"], T)  # exclude the one-time nextId write from the jobs' gas
        for label, prompt in JOBS.items():
            log(f"job {label}: {prompt!r}")
            jr = {"prompt": prompt, "seed": seed_of(prompt)}
            skip, lowres = label.startswith("B"), label.startswith("D")
            prover = roles["prover_cheat" if (skip or lowres) else "prover_honest"]
            states, image, gen = prove(m, sched, prompt, skip, lowres)
            jr["generation"] = gen
            from PIL import Image

            Image.fromarray(image).save(os.path.join(out, f"{label}.png"))
            job = job_descriptor(m, prompt)
            t0 = time.time()
            c = commit_v2(job, states, image, workers=4)
            jr["kzg_commit_seconds"] = time.time() - t0
            jr["root"], jr["image_digest"] = c.root.hex(), c.image_digest.hex()
            jr["delivered_state_shape"] = list(states[0].shape)
            start = len(ch.txlog)
            b0 = ch.block()
            jid = cb.post_accept_commit(ch, c, profile, K, roles["client"], prover, label)
            jr["id"] = jid
            jr["blocks"] = {"posted": b0 + 1}
            cb.challenge(ch, jid, roles["verifier"], label)
            steps = cb.challenged_steps(ch, c, jid, K)
            jr["challenged_steps"] = steps
            jr["blocks"]["revealed"] = ch.block()
            leaves = required_leaves(steps, T)
            openings = {leaf: open_v2(c, leaf) for leaf in leaves}
            try:
                rows = cb.deliver(ch, c, jid, steps, prover, label)
            except RuntimeError as ex:  # the contract rejects evidence with the wrong layout (H1)
                rows = []
                jr["delivery_rejected"] = str(ex)
                failed = [t for t in ch.txlog[start:] if t.get("reverted")]
                jr["rejected_tx_gas"] = [t["gas"] for t in failed]
                # the verifier's own layout check rejects the same objects
                try:
                    decode_evidence(openings[1], c.objects[1].sidecar.blobs, job)
                    jr["verifier_layout_check"] = "accepted"
                except ValueError as vex:
                    jr["verifier_layout_check"] = f"rejected: {vex}"
            jr["delivery"] = {"objects": len(leaves), "txs": len(rows), "blobs": sum(r["blobs"] for r in rows)}
            if not rows:  # no evidence: the response window runs out, the prover is slashed
                cb.pass_until_deadline(ch, jid)
                ch.send("timeout", roles["verifier"], "timeout(uint256)", jid, job=label)
            else:
                jr["blocks"]["evidence_complete"] = ch.block()
                # ---- verifier: check the job digest, download, check the layout, recompute
                t0 = time.time()
                ev, malformed = fetch_evidence(ch, jid, job, openings, rows)
                res = recheck(m, sched, prompt, steps, ev, VERIFIER,
                              perturb=grey_rel if label.startswith("C") else 0.0, malformed=malformed)
                jr["verify_seconds"] = time.time() - t0
                jr["malformed"] = {str(k_): v_ for k_, v_ in malformed.items()}
                v = verdicts(res, prof)
                jr["verifier"] = {"residuals": {str(c_): r for c_, r in res.items()},
                                  "verdicts": {str(c_): x for c_, x in v.items()}}
                fails = [c_ for c_ in v if v[c_] == "fail"]
                greys = [c_ for c_ in v if v[c_] == "grey"]
                if malformed:  # M5: the lowest check that uses a malformed object, residual UINT64_MAX
                    check = min(check_for_leaf(leaf, steps, T) for leaf in malformed)
                    residual = UINT64_MAX
                elif fails or greys:
                    check = max(fails, key=lambda c_: res[c_]) if fails else greys[0]
                    residual = scale_residual(res[check])
                if malformed or fails or greys:
                    cb.report(ch, jid, roles["verifier"], check, residual, True, label)
                    jr["report"] = {"check": check, "residual_scaled": residual,
                                    "verdict": "fail" if (malformed or fails) else "grey"}
                    jr["blocks"]["reported"] = ch.block()
                    if malformed or fails:  # the cheater does not appeal; the appeal window runs out
                        cb.pass_until_deadline(ch, jid)
                        ch.send("timeout", roles["verifier"], "timeout(uint256)", jid, job=label)
                    else:  # grey: escalated once; the reference arbiter fetches and re-checks every check
                        t0 = time.time()
                        aev, amal = fetch_evidence(ch, jid, job, openings, rows)
                        ares = recheck(m, sched, prompt, steps, aev, R, malformed=amal)
                        jr["arbiter_seconds"] = time.time() - t0
                        order = check_indices(steps, T)
                        scaled = [scale_residual(ares[c_]) for c_ in order]
                        jr["arbiter"] = {"residuals": {str(c_): ares[c_] for c_ in order},
                                         "pass": all(s_ <= prof["tau_pass"][c_] for s_, c_ in zip(scaled, order))}
                        cb.arbitrate(ch, jid, roles["arbiter"], scaled, label)
                else:  # nothing to dispute: settle after the dispute window
                    cb.pass_until_deadline(ch, jid)
                    ch.send("finalize", roles["verifier"], "finalize(uint256)", jid, job=label)
            jr["blocks"]["settled"] = ch.block()
            view = cb.job_view(ch, jid)
            jr["outcome"] = cb.OUTCOMES[view["outcome"]]
            att = ch.call("attestationOf(bytes32,address)((uint8,uint64,uint64))", "0x" + c.image_digest.hex(), prover)
            jr["attestation"] = {"raw": att, "status": cb.OUTCOMES[int(att.strip("()").split(",")[0])]}
            jr["credits_wei"] = {r: cb.credit(ch, addr) for r, addr in roles.items()}
            cb.withdraw_all(ch, list(roles.values()), label)
            txs = ch.txlog[start:]
            jr["txs"] = [{k2: t[k2] for k2 in ("name", "block", "gas", "blob_gas", "blobs", "from") if k2 in t}
                         for t in txs]
            jr["gas_total"] = sum(t["gas"] for t in txs)
            jr["blob_gas_total"] = sum(t["blob_gas"] for t in txs)
            jr["blocks"]["latency_post_to_settle"] = jr["blocks"]["settled"] - jr["blocks"]["posted"]
            result["jobs"][label] = jr
            log(f"  -> {jr['outcome']} (attestation {jr['attestation']['status']}), steps {steps}, "
                f"gas {jr['gas_total']:,}, blobs {jr['delivery']['blobs']}")
        bal1 = {r: ch.balance(addr) for r, addr in roles.items()}
        gas_paid = {r: 0 for r in roles}
        for t in ch.txlog[first_tx:]:
            for r, addr in roles.items():
                if t.get("from") == addr.lower():
                    gas_paid[r] += t["gas"] * t["gas_price_wei"] + t["blob_gas"] * t["blob_gas_price_wei"]
        result["balances_wei"] = {r: {"before": bal0[r], "after": bal1[r], "delta": bal1[r] - bal0[r],
                                      "fees_paid": gas_paid[r], "protocol_delta": bal1[r] - bal0[r] + gas_paid[r]}
                                  for r in roles}
        result["roles"] = roles
        result["deploy_gas"] = ch.txlog[0]["gas"]
        result["env"] = {"forge": cb.sh(cb.FORGE, "--version").splitlines()[0], "hardfork": ch.hardfork,
                         "torch": torch.__version__, "date": time.strftime("%Y-%m-%d %H:%M")}
    result["timing_s"]["total"] = time.time() - t_start
    result["all_outcomes_as_expected"] = all(result["jobs"][k]["outcome"] == v for k, v in EXPECTED.items())
    with open(os.path.join(out, "e2e_results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=str)
    write_md(result, out)
    log(f"done in {result['timing_s']['total']:.0f}s; outcomes as expected: {result['all_outcomes_as_expected']}")


def eth(w: int) -> str:
    return f"{w / 1e18:+.6f}"


def write_md(r: dict, out: str):
    c = r["config"]
    L = ["# E8 端到端演示（本地 anvil，真实 blob 交易，CPU 上真实扩散）", "",
         f"- 生成时间：{r['env']['date']}；{r['env']['forge']}；anvil 硬分叉 {r['env']['hardfork']}；torch {r['env']['torch']}，"
         f"{c['threads']} 线程，只用 CPU。",
         f"- 模型：{c['model']}" + ("。**注意：这次用的是小型测试模型，不是 SD1.5**" if c["tiny_fallback"] else "") +
         f"（{c['memory_note']}）。",
         f"- 生成：{c['resolution']} px，潜变量 {c['latent_shape']}，Euler ancestral {c['steps']} 步，CFG {c['guidance']}，"
         f"每个作业抽查 k = {c['k']} 步。出图方和参考仲裁用同一参考配置（fp32、SDPA、4 线程），验证方用经典注意力实现。",
         f"- 跳步作弊：只在第 {', '.join(map(str, c['skip_cheat_network_steps']))} 步调用网络，其余步复用上一步的噪声预测；"
         "只有 3 步是真算的，k = 4 时必然抽中至少一个被跳的步。",
         "- 灰区作业：出图方是诚实的；**灰区是模拟出来的**：验证方把自己重算的噪声预测加上一个随机方向的扰动，"
         "相对大小取 √(τ_pass·τ_fail)，正好落在灰区里，模拟一台误差偏大的验证机器。参考仲裁不加扰动。",
         "- 低分辨率作弊（第四个作业，复现审查意见 H1）：作业描述要求潜变量 "
         f"{c['latent_shape']}，出图方实际按一半边长生成（UNet 计算量约为 1/4），轨迹本身前后一致；"
         "发任务时链上已登记状态和图像的描述哈希，交付时合约拒收，出图方期满被罚。",
         "- 挑战之后再揭示随机数：随机数取挑战所在区块之后第 2 个区块的哈希，由任何人调用 reveal 抽步。",
         "- 容差档在演示作业之前定好：每步 τ_pass = 3 × 标定最大误差（2 个标定提示词 × 2 种良性 CPU 变体），"
         "τ_fail = 2 × τ_pass；x_T 检查精确相等；图像检查 τ_pass = max(3 × 标定最大值, 1 个灰度级)。", "",
         "## 容差档（链上整数，= 误差 × 1e9）", "",
         "| 检查 | " + " | ".join(["x_T"] + [f"第{s}步" for s in range(1, c["steps"] + 1)] + ["图像"]) + " |",
         "|---|" + "---|" * (c["steps"] + 2),
         "| τ_pass | " + " | ".join(map(str, r["calibration"]["tau_pass"])) + " |",
         "| τ_fail | " + " | ".join(map(str, r["calibration"]["tau_fail"])) + " |", "",
         "## 四个作业", "",
         "| 作业 | 抽中的步 | 交付对象 / blob / blob 交易 | 验证方结论 | 链上结局 | 凭证 | 区块数（发任务→结算） | gas（含提款） | 预期 |",
         "|---|---|---|---|---|---|---|---|---|"]
    expected = EXPECTED
    for name, j in r["jobs"].items():
        rep = j.get("report")
        concl = "全部通过，不提争议" if not rep else f"第 {rep['check']} 项 {rep['verdict']}（{rep['residual_scaled']:,}）"
        if "delivery_rejected" in j:
            concl = "合约拒收交付（BadDescriptor）；验证方的布局检查也拒收"
        d = j["delivery"]
        L.append(f"| {name} | {j['challenged_steps']} | {d['objects']} / {d['blobs']} / {d['txs']} | {concl} | {j['outcome']} | "
                 f"{j['attestation']['status']} | {j['blocks']['latency_post_to_settle']} | {j['gas_total']:,} | "
                 f"{'✓' if j['outcome'] == expected[name] else '✗ 预期 ' + expected[name]} |")
    L += ["", "各检查的残差（验证方；灰区作业另列参考仲裁）：", ""]
    for name, j in r["jobs"].items():
        if "verifier" not in j:
            L.append(f"- {name}：没有证据上链（{j.get('verifier_layout_check', '')}）")
            continue
        cells = ", ".join(f"{k}: {v:.3g}" for k, v in j["verifier"]["residuals"].items())
        L.append(f"- {name} 验证方：{cells}")
        if "arbiter" in j:
            cells = ", ".join(f"{k}: {v:.3g}" for k, v in j["arbiter"]["residuals"].items())
            L.append(f"- {name} 参考仲裁：{cells}（{'全部 ≤ τ_pass' if j['arbiter']['pass'] else '有超过 τ_pass 的项'}）")
    L += ["", "（检查编号：0 = x_T 与种子派生值的最大绝对差；1..8 = 该步 rel_eps；9 = 图像 8×8 块平均误差最大值，单位灰度级。）", "",
          "## 各方资金变动（全部作业合计，ETH）", "",
          "| 角色 | 余额变化 | 其中交易费 | 协议内收支（余额变化 + 交易费） |", "|---|---|---|---|"]
    for role, b in r["balances_wei"].items():
        L.append(f"| {role} | {eth(b['delta'])} | {eth(-b['fees_paid'])} | {eth(b['protocol_delta'])} |")
    L += ["", f"押金参数：托管货款 {r['config']['escrow_wei'] / 1e18:g} ETH，仲裁费预算 {cb.PARAMS['arbiterFee'] / 1e18:g}，"
          f"出图方保证金 {cb.PARAMS['minProverBond'] / 1e18:g}，挑战押金 {cb.PARAMS['challengeBond'] / 1e18:g}，"
          f"争议押金 {cb.PARAMS['disputeBond'] / 1e18:g}，赏金上限 {cb.PARAMS['bounty'] / 1e18:g}（ETH，本地测试链）。", "",
          "## 每笔交易", ""]
    for name, j in r["jobs"].items():
        L.append(f"**{name}**：" + "；".join(f"{t['name']} {t['gas']:,}" + (f"（{t['blobs']} blob）" if t["blobs"] else "")
                                            for t in j["txs"]))
        L.append("")
    tm = r["timing_s"]
    L += ["## 用时（秒）", "",
          f"模型加载 {tm['model_load']:.0f}；标定 {tm['calibration']:.0f}；全程 {tm['total']:.0f}。"
          + "；".join(f"{n}：生成 {j['generation']['seconds']:.1f}（网络 {j['generation']['network_steps']} 步），"
                     f"KZG 承诺 {j['kzg_commit_seconds']:.1f}，验证 {j.get('verify_seconds', 0):.1f}"
                     + (f"，仲裁 {j['arbiter_seconds']:.1f}" if "arbiter_seconds" in j else "")
                     for n, j in r["jobs"].items()), "",
          f"全部结局符合预期：{'是' if r['all_outcomes_as_expected'] else '否'}。", ""]
    with open(os.path.join(out, "E2E.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
