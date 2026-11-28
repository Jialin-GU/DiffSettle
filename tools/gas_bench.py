"""Measure real transaction gas (receipt gasUsed, incl. intrinsic + calldata) of SpotCheck on a local
anvil chain. Uses anvil's unlocked dev accounts via `cast send --unlocked` (no private keys handled).

usage: python tools/gas_bench.py  -> results/gas.json, results/gas.md
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
from vgen.spec import MerkleTree, challenge_steps, num_leaves, sha256  # noqa: E402

FOUNDRY = os.path.expanduser(r"~\.foundry\bin")
CAST, ANVIL, FORGE = (os.path.join(FOUNDRY, x + ".exe") for x in ("cast", "anvil", "forge"))
RPC = "http://127.0.0.1:8545"
BOND, CBOND = 10**18, 10**17


def sh(*args, cwd=None) -> str:
    r = subprocess.run(args, capture_output=True, text=True, cwd=cwd)
    if r.returncode:
        raise RuntimeError(f"{args[:3]}...: {r.stderr.strip()[:2000]}")
    return r.stdout.strip()


def rpc(method, params=()):
    req = urllib.request.Request(RPC, json.dumps({"jsonrpc": "2.0", "id": 1, "method": method,
                                                  "params": list(params)}).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        out = json.loads(r.read())
    if "error" in out:
        raise RuntimeError(out["error"])
    return out["result"]


def send(sender, to, sig, *args, value=0) -> dict:
    out = sh(CAST, "send", "--rpc-url", RPC, "--unlocked", "--from", sender, "--json",
             *(["--value", str(value)] if value else []), to, sig, *map(str, args))
    rec = json.loads(out)
    if int(rec["status"], 16) != 1:
        raise RuntimeError(f"tx failed: {sig}")
    return rec


def arr(xs) -> str:
    return "[" + ",".join(xs) + "]"


def h(b: bytes) -> str:
    return "0x" + b.hex()


def opening(tree, digests, steps, T):
    leaves = [s + i for s in steps for i in (0, 1)] + [1, T + 1, T + 2]
    return arr(h(digests[l]) for l in leaves), arr(arr(h(p) for p in tree.proof(l)) for l in leaves), leaves


def main():
    anvil = subprocess.Popen([ANVIL, "--port", "8545", "--hardfork", "prague", "--silent"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                rpc("eth_blockNumber")
                break
            except Exception:
                time.sleep(0.2)
        prover, challenger, arbiter = rpc("eth_accounts")[:3]
        out = sh(FORGE, "create", "src/SpotCheck.sol:SpotCheck", "--rpc-url", RPC, "--unlocked", "--from", prover,
                 "--broadcast", "--json", "--constructor-args", str(BOND), str(CBOND), arbiter,
                 cwd=os.path.join(ROOT_DIR, "contracts"))
        dep = json.loads(out[out.index("{"):])
        sc = dep["deployedTo"]
        deploy_gas = int(rpc("eth_getTransactionReceipt", [dep["transactionHash"]])["gasUsed"], 16)
        rows, next_id = [], 0
        for T in (20, 30, 50):
            for k in (1, 2, 4, 8):
                digests = [sha256(f"bench-{T}-{k}-{i}".encode()) for i in range(num_leaves(T))]
                tree = MerkleTree(digests)
                g = {"T": T, "k": k}
                rec = send(prover, sc, "commit(bytes32,bytes32,uint32,uint8,bytes32[])", h(tree.root), h(digests[0]),
                           T, k, arr(h(p) for p in tree.proof(0)), value=BOND)
                g["commit"] = int(rec["gasUsed"], 16)
                commit_block = int(rec["blockNumber"], 16)
                jid = next_id
                next_id += 1
                rpc("anvil_mine", ["0x3"])
                rec = send(challenger, sc, "challenge(uint256)", jid, value=CBOND)
                g["challenge"] = int(rec["gasUsed"], 16)
                rand = bytes.fromhex(rpc("eth_getBlockByNumber", [hex(commit_block + 2), False])["hash"][2:])
                steps = challenge_steps(rand, tree.root, T, k)
                onchain = sh(CAST, "call", "--rpc-url", RPC, sc, "challengeSteps(bytes32,bytes32,uint32,uint8)(uint32[])",
                             h(rand), h(tree.root), str(T), str(k))
                assert json.loads(onchain.split(" [")[0]) == steps, (onchain, steps)
                dig, prf, leaves = opening(tree, digests, steps, T)
                rec = send(prover, sc, "respond(uint256,bytes32[],bytes32[][])", jid, dig, prf)
                g["respond"] = int(rec["gasUsed"], 16)
                g["respond_calldata_bytes"] = (len(sh(CAST, "calldata", "respond(uint256,bytes32[],bytes32[][])",
                                                      str(jid), dig, prf)) - 2) // 2
                g["opened_leaves"] = len(leaves)
                rpc("anvil_mine", [hex(51)])
                g["finalize"] = int(send(challenger, sc, "finalize(uint256)", jid)["gasUsed"], 16)
                rows.append(g)
                print(g, flush=True)
        # dispute path and timeout path (T = 30, k = 4)
        T, k = 30, 4
        digests = [sha256(f"dispute-{i}".encode()) for i in range(num_leaves(T))]
        tree = MerkleTree(digests)
        extra = {}
        for path in ("dispute", "timeout"):
            rec = send(prover, sc, "commit(bytes32,bytes32,uint32,uint8,bytes32[])", h(tree.root), h(digests[0]), T, k,
                       arr(h(p) for p in tree.proof(0)), value=BOND)
            jid, commit_block = next_id, int(rec["blockNumber"], 16)
            next_id += 1
            rpc("anvil_mine", ["0x3"])
            send(challenger, sc, "challenge(uint256)", jid, value=CBOND)
            if path == "dispute":
                rand = bytes.fromhex(rpc("eth_getBlockByNumber", [hex(commit_block + 2), False])["hash"][2:])
                steps = challenge_steps(rand, tree.root, T, k)
                dig, prf, _ = opening(tree, digests, steps, T)
                send(prover, sc, "respond(uint256,bytes32[],bytes32[][])", jid, dig, prf)
                extra["dispute"] = int(send(challenger, sc, "dispute(uint256,uint32)", jid, steps[0], value=CBOND)["gasUsed"], 16)
                extra["resolve"] = int(send(arbiter, sc, "resolve(uint256,bool)", jid, "true")["gasUsed"], 16)
            else:
                rpc("anvil_mine", [hex(51)])
                extra["timeout"] = int(send(challenger, sc, "timeout(uint256)", jid)["gasUsed"], 16)
        result = {"deploy": deploy_gas, "rows": rows, "dispute_path_T30_k4": extra,
                  "env": {"forge": sh(FORGE, "--version").splitlines()[0], "solc": "0.8.28", "evm": "prague",
                          "optimizer_runs": 200, "chain": "anvil (local)"}}
    finally:
        anvil.terminate()
    os.makedirs(os.path.join(ROOT_DIR, "results"), exist_ok=True)
    with open(os.path.join(ROOT_DIR, "results", "gas.json"), "w") as f:
        json.dump(result, f, indent=1)
    md = ["| T 步数 | k 抽查步数 | 打开的叶子数 | commit | challenge | respond | respond calldata (字节) | finalize |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['T']} | {r['k']} | {r['opened_leaves']} | {r['commit']:,} | {r['challenge']:,} | {r['respond']:,} | "
           f"{r['respond_calldata_bytes']:,} | {r['finalize']:,} |" for r in rows]
    md += ["", f"部署：{deploy_gas:,} gas；争议路径（T=30, k=4）：dispute {extra['dispute']:,}、resolve {extra['resolve']:,}；"
               f"超时罚没 timeout {extra['timeout']:,}。", "",
           "数字是本地 anvil（prague 硬分叉）上真实交易回执的 gasUsed，含 21000 基础费和 calldata 费用。"]
    with open(os.path.join(ROOT_DIR, "results", "gas.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
