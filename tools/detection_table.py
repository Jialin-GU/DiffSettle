"""Exact detection probabilities and deterrence bonds for the spot-check protocol.

A cheating prover deviates on d of T steps (fraction f = d/T); an audit opens k distinct steps chosen
uniformly. Assuming every deviating step is caught when opened (to be validated by the gate run):
    P(caught | audited) = 1 - C(T-d, k) / C(T, k)                       (hypergeometric)
Batch view: N jobs per commitment, m of them audited (uniformly), the cheater cheats on a fraction g of jobs.
Deterrence: P(caught) * bond >= saved compute; saved compute = g*N*f*alpha*C_job (alpha = share of a step's
cost that the cheat saves). Bonds below are expressed in units of C_job (cost of one honest job).
"""
from math import comb


def p_job(T: int, d: int, k: int) -> float:
    k = min(k, T)
    return 1.0 - comb(T - d, k) / comb(T, k) if d > 0 else 0.0


def p_batch(N: int, m: int, cheated_jobs: int, T: int, d: int, k: int) -> float:
    """m audited jobs drawn without replacement from N; each audited cheated job caught w.p. p_job."""
    pj = p_job(T, d, k)
    # P(no detection) = sum_j P(j cheated jobs among the m audited) * (1 - pj)^j
    miss = sum(comb(cheated_jobs, j) * comb(N - cheated_jobs, m - j) / comb(N, m) * (1 - pj) ** j
               for j in range(0, min(m, cheated_jobs) + 1))
    return 1.0 - miss


def main():
    T = 30
    print("## 单个作业被审计时的检出概率（T = 30）\n")
    print("| 作弊步数 d（占比） | k=1 | k=2 | k=4 | k=8 |")
    print("|---|---|---|---|---|")
    for d in (1, 3, 8, 15, 30):
        print(f"| {d}（{d / T:.0%}） | " + " | ".join(f"{p_job(T, d, k):.3f}" for k in (1, 2, 4, 8)) + " |")
    print("\n## 批量承诺：N = 1000 个作业、每批审计 m 个、每个抽 k = 4 步（T = 30）\n")
    print("保证金单位：一个诚实作业的算力成本 C_job；α = 1（被作弊的步完全省掉）。"
          "“仅保证金”= 省下的算力 ÷ 检出概率；“加托管货款”= 被抓时同时扣下本批货款"
          "（按零利润、每个作业货款 = C_job 计）后还需要的保证金。\n")
    print("| 作弊方式 | 检出概率 m=5 | m=10 | m=20 | 保证金（仅保证金，m=10） | 保证金（加托管货款，m=10） |")
    print("|---|---|---|---|---|---|")
    N, k = 1000, 4
    worst = 0.0
    for label, g_jobs, d in (("全部作业都换模型（每步都偏）", 1000, 30), ("10% 作业全换模型", 100, 30),
                             ("全部作业各跳 1 步（3%）", 1000, 1), ("1% 作业各跳 1 步", 10, 1),
                             ("1 个作业全换模型", 1, 30)):
        ps = [p_batch(N, m, g_jobs, T, d, k) for m in (5, 10, 20)]
        saved = g_jobs * d / T  # in units of C_job, alpha = 1
        bond = saved / ps[1] if ps[1] > 0 else float("inf")
        escrow = max(0.0, bond - N)
        worst = max(worst, escrow)
        print(f"| {label} | " + " | ".join(f"{p:.3f}" for p in ps) + f" | {bond:,.1f} | {escrow:,.1f} |")
    print(f"\n加托管货款时，上表各策略需要的保证金最大为 {worst:,.1f} C_job。")


if __name__ == "__main__":
    main()
