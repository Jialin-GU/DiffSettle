"""Mutation check for the DiffSettle test suite: plant one known bug at a time in src/DiffSettle.sol,
run the unit and invariant tests, record which tests catch it, restore the original source.

usage (from the repository root):
  CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe contracts/script/mutation_check.py
writes results/chain/mutation_check.md. The original contract is restored even on errors.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CONTRACTS = os.path.dirname(HERE)
ROOT = os.path.dirname(CONTRACTS)
SRC = os.path.join(CONTRACTS, "src", "DiffSettle.sol")
FORGE = os.path.join(os.path.expanduser("~"), ".foundry", "bin", "forge" + (".exe" if os.name == "nt" else ""))

MUTATIONS = [
    ("uncapped bounty (claimant takes the whole bond)",
     "uint256 paid = bounty < bond ? bounty : bond;", "uint256 paid = bond;"),
    ("finalize without complete evidence",
     "if (st != Stage.Committed && st != Stage.Responded) revert BadStage();",
     "if (st != Stage.Committed && st != Stage.Responded && st != Stage.Revealed) revert BadStage();"),
    ("claim bond bucket not cleared at settlement",
     "        j.claimBond = 0;\n        _credit(j.prover, s.toProver);", "        _credit(j.prover, s.toProver);"),
    ("push payment to the prover instead of a credit",
     "        _credit(j.prover, s.toProver);",
     "        if (s.toProver != 0) { (bool okp,) = payable(j.prover).call{value: s.toProver}(\"\"); require(okp); "
     "totalLiabilities -= s.toProver; }"),
    ("a closed job can be timed out again",
     "if (st == Stage.None || st == Stage.Committed || st == Stage.Responded || st == Stage.Closed) {",
     "if (st == Stage.None || st == Stage.Committed || st == Stage.Responded) {"),
    ("BLOBHASH check skipped",
     "if (h == bytes32(0) || h != it.vhashes[start + b]) revert BlobMismatch(leaf, start + b);",
     "h;"),
    ("descriptor not checked against the job layout (H1)",
     "if (it.descriptorHash != (isImage ? j.imageDesc : j.stateDesc)) revert BadDescriptor(leaf);", ""),
    ("refuted grey report keeps the whole bond (M4)",
     "else s.toClaimant = cb - repay;", "else { s.toClaimant = cb; s.toClient -= repay; }"),
    ("attestation not monotone (first settlement wins, M3)",
     "if (_rank(outcome) > _rank(a.outcome)) {", "if (a.outcome == Outcome.None) {"),
]


def run_tests() -> tuple[list[str], str]:
    env = dict(os.environ, FOUNDRY_INVARIANT_RUNS="32", FOUNDRY_INVARIANT_DEPTH="300")
    r = subprocess.run([FORGE, "test", "--match-path", "test/DiffSettle*"], cwd=CONTRACTS, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=env)
    out = (r.stdout or "") + (r.stderr or "")
    failed = sorted(set(re.findall(r"\[FAIL[^\]]*\]\s+([A-Za-z0-9_]+)", out)))
    if "Compiler run failed" in out:
        failed = ["(does not compile)"]
    return failed, out


COUNTS = os.path.join(ROOT, "results", "chain", "invariant_action_counts.csv")


def main():
    original = open(SRC, encoding="utf-8").read()
    counts_before = open(COUNTS, encoding="utf-8").read() if os.path.exists(COUNTS) else None
    backup = tempfile.NamedTemporaryFile(delete=False, suffix=".sol")
    backup.write(original.encode())
    backup.close()
    rows = []
    try:
        base, out = run_tests()
        if base:
            sys.exit(f"the unmutated suite fails: {base}\n{out[-2000:]}")
        for name, old, new in MUTATIONS:
            if original.count(old) != 1:
                rows.append((name, ["(pattern not found: mutation not applied)"]))
                continue
            with open(SRC, "w", encoding="utf-8", newline="\n") as f:
                f.write(original.replace(old, new))
            failed, _ = run_tests()
            rows.append((name, failed))
            print(f"{name}: {', '.join(failed) or 'NOT CAUGHT'}", flush=True)
    finally:
        shutil.copyfile(backup.name, SRC)
        os.remove(backup.name)
        # the invariant runs above append to the per-run action counts: restore the file
        if counts_before is None:
            if os.path.exists(COUNTS):
                os.remove(COUNTS)
        else:
            with open(COUNTS, "w", encoding="utf-8") as f:
                f.write(counts_before)
    lines = ["# 变异检查（contracts/script/mutation_check.py）", "",
             "每次在 `src/DiffSettle.sol` 里植入一个已知缺陷，跑单元测试和不变量测试（32 轮 × 300 次调用），"
             "记录哪些测试失败，然后恢复原文件。[实测]", "",
             "| 植入的缺陷 | 抓到它的测试 |", "|---|---|"]
    lines += [f"| {n} | {', '.join(f'`{t}`' for t in f) if f else '**没有抓到**'} |" for n, f in rows]
    caught = sum(1 for _, f in rows if f and not f[0].startswith("("))
    lines += ["", f"共 {len(rows)} 个缺陷，被抓到 {caught} 个。", ""]
    out_path = os.path.join(ROOT, "results", "chain", "mutation_check.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
