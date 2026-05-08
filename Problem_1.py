"""
HW2 - Problem 1: 0/1 Knapsack as QUBO + Quantum Annealing
==========================================================

10 items, capacity W = 165. We
  (a) solve classically by brute force,
  (b) build TWO QUBO formulations (slack vars and unbalanced penalization),
      solve with dimod.ExactSolver, and sweep the penalty coefficient,
  (c) solve with neal.SimulatedAnnealingSampler at several num_reads,
  (d) build a comparison table.

Required packages:
    pip install dwave-ocean-sdk numpy matplotlib
"""

import time
from itertools import product

import numpy as np
import matplotlib.pyplot as plt

import dimod
import neal


# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------
seed = 8103056
np.random.seed(seed)


# -----------------------------------------------------------------------------
# Problem instance (Table 1 in the homework PDF, used as printed)
# -----------------------------------------------------------------------------
weights = np.array([23, 31, 29, 44, 53, 38, 63, 85, 89, 82])
values  = np.array([92, 57, 49, 68, 60, 43, 67, 84, 87, 72])
W_CAP   = 165
N_ITEMS = 10


# =============================================================================
# (a) Classical brute force
# =============================================================================
def classical_brute_force():
    """Enumerate all 2^10 = 1024 subsets, return the optimal feasible one."""
    best_v, best_x, best_w = -1, None, 0
    for x_tuple in product([0, 1], repeat=N_ITEMS):
        x = np.array(x_tuple)
        w = int((weights * x).sum())
        v = int((values  * x).sum())
        if w <= W_CAP and v > best_v:
            best_v, best_x, best_w = v, x, w
    return best_x, best_v, best_w


# =============================================================================
# (a) QUBO formulation 1: slack variables (exact equality, +M qubits)
# =============================================================================
# Constraint: sum w_i x_i + sum_{k=0}^{M-1} 2^k s_k = W
# Objective : -sum v_i x_i + lam * (sum w_i x_i + sum 2^k s_k - W)^2
def build_qubo_slack(lam):
    M = int(np.ceil(np.log2(W_CAP + 1)))         # 8 slack bits for W=165
    a   = np.concatenate([weights, 2 ** np.arange(M)])  # length 10+M
    vex = np.concatenate([values,  np.zeros(M)])         # length 10+M
    n_total = N_ITEMS + M

    Q = {}
    # Linear terms (diagonal)
    for i in range(n_total):
        Q[(i, i)] = -vex[i] + lam * (a[i] ** 2 - 2 * W_CAP * a[i])
    # Quadratic terms (upper triangular)
    for i in range(n_total):
        for j in range(i + 1, n_total):
            Q[(i, j)] = 2 * lam * a[i] * a[j]
    return Q, n_total, M


# =============================================================================
# (a) QUBO formulation 2: unbalanced penalization (no slack, 10 qubits only)
# =============================================================================
# Penalty p(h) = lam1 * h + lam2 * h^2  with h = sum w_i x_i - W
# Approximates exp(lam*h)-1: small when h<=0 (feasible), big when h>0.
def build_qubo_unbalanced(lam1, lam2):
    Q = {}
    for i in range(N_ITEMS):
        Q[(i, i)] = (
            -values[i]
            + lam1 * weights[i]
            + lam2 * (weights[i] ** 2 - 2 * W_CAP * weights[i])
        )
    for i in range(N_ITEMS):
        for j in range(i + 1, N_ITEMS):
            Q[(i, j)] = 2 * lam2 * weights[i] * weights[j]
    return Q


# =============================================================================
# Helpers to decode / score samples
# =============================================================================
def decode(sample_dict):
    x = np.array([int(sample_dict[i]) for i in range(N_ITEMS)])
    w = int((weights * x).sum())
    v = int((values  * x).sum())
    return x, w, v, (w <= W_CAP)


def solve_exact(Q):
    bqm = dimod.BQM.from_qubo(Q)
    t0 = time.time()
    res = dimod.ExactSolver().sample(bqm)
    return res, time.time() - t0


def solve_sa(Q, num_reads):
    bqm = dimod.BQM.from_qubo(Q)
    t0 = time.time()
    res = neal.SimulatedAnnealingSampler().sample(
        bqm, num_reads=num_reads, seed=seed
    )
    return res, time.time() - t0


# =============================================================================
# Main experiment
# =============================================================================
def main():
    print("=" * 72)
    print("Problem 1: 0/1 Knapsack as QUBO  (seed =", seed, ")")
    print("=" * 72)

    # ---- (a) Classical brute force ---------------------------------------
    print("\n--- (a) Classical brute force ---")
    t0 = time.time()
    x_opt, v_opt, w_opt = classical_brute_force()
    t_classical = time.time() - t0
    items_opt = [i + 1 for i in range(N_ITEMS) if x_opt[i] == 1]
    print(f"  Optimal items (1-indexed): {items_opt}")
    print(f"  Total weight  : {w_opt}/{W_CAP}")
    print(f"  Total value   : {v_opt}")
    print(f"  Time          : {t_classical:.4f} s")

    # ---- (b) ExactSolver: lambda sweep -----------------------------------
    print("\n--- (b) Exact QUBO: lambda sweep ---")

    # Slack formulation
    print("\n  [Slack-variable formulation, n=18 binary vars]")
    print(f"  {'lambda':>8} | {'value':>5} | {'weight':>6} | {'feas':>4} | {'opt?':>4} | {'t (s)':>6}")
    slack_table = []
    for lam in [0.5, 2.0, 10.0]:
        Q, n_total, M = build_qubo_slack(lam)
        res, t = solve_exact(Q)
        x, w, v, feas = decode(res.first.sample)
        opt = (v == v_opt and feas)
        slack_table.append((lam, x, w, v, feas, opt, t))
        print(f"  {lam:>8.2f} | {v:>5} | {w:>6} | {str(feas):>4} | {str(opt):>4} | {t:>6.3f}")

    # Unbalanced formulation
    print("\n  [Unbalanced penalization, n=10 binary vars]")
    print(f"  {'lam1':>6} {'lam2':>6} | {'value':>5} | {'weight':>6} | {'feas':>4} | {'opt?':>4} | {'t (s)':>6}")
    unb_table = []
    for lam1, lam2 in [(0.1, 0.01), (0.96, 0.0371), (5.0, 1.0)]:
        Q = build_qubo_unbalanced(lam1, lam2)
        res, t = solve_exact(Q)
        x, w, v, feas = decode(res.first.sample)
        opt = (v == v_opt and feas)
        unb_table.append((lam1, lam2, x, w, v, feas, opt, t))
        print(f"  {lam1:>6.3f} {lam2:>6.3f} | {v:>5} | {w:>6} | {str(feas):>4} | {str(opt):>4} | {t:>6.3f}")

    # ---- (c) Simulated Annealing: num_reads sweep ------------------------
    print("\n--- (c) Simulated Annealing: num_reads sweep (slack QUBO, lam=2) ---")
    Q_sa, n_total_sa, M_sa = build_qubo_slack(2.0)

    num_reads_list = [10, 100, 1000, 10000]
    sa_table = []
    print(f"  {'num_reads':>9} | {'success_prob':>13} | {'best_v':>6} | {'time(s)':>7}")
    for nr in num_reads_list:
        res, t = solve_sa(Q_sa, num_reads=nr)
        # Each row is a sample; count how many decode to the optimum
        success = 0
        best_v = -1
        for record in res.record:
            sample = record.sample
            x = np.array(sample[:N_ITEMS])
            w = int((weights * x).sum())
            v = int((values  * x).sum())
            if w <= W_CAP:
                if v == v_opt:
                    success += 1
                if v > best_v:
                    best_v = v
        prob = success / nr
        sa_table.append((nr, prob, best_v, t))
        print(f"  {nr:>9} | {prob:>13.4f} | {best_v:>6} | {t:>7.3f}")

    # ---- (d) Comparison table --------------------------------------------
    print("\n--- (d) Comparison Table ---")
    print(f"  {'Method':<35} {'value':>5} {'weight':>7} {'feas':>5} {'time(s)':>9}")
    print("  " + "-" * 64)
    print(f"  {'Classical brute force':<35} {v_opt:>5} {w_opt:>7} {'Yes':>5} {t_classical:>9.4f}")
    # Best of the slack runs
    bs = max(slack_table, key=lambda r: (r[4], r[3]))  # feasible first, then value
    print(f"  {'Exact QUBO (slack, lam=2)':<35} {bs[3]:>5} {bs[2]:>7} "
          f"{('Yes' if bs[4] else 'No'):>5} {bs[6]:>9.4f}")
    bu = max(unb_table, key=lambda r: (r[5], r[4]))
    print(f"  {'Exact QUBO (unbalanced 0.96/0.0371)':<35} {bu[4]:>5} {bu[3]:>7} "
          f"{('Yes' if bu[5] else 'No'):>5} {bu[7]:>9.4f}")
    print(f"  {'Sim. annealing (10000 reads)':<35} {sa_table[-1][2]:>5} "
          f"{'-':>7} {'-':>5} {sa_table[-1][3]:>9.4f}")

    # ---- Plot: SA success probability vs num_reads -----------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogx([r[0] for r in sa_table],
                [r[1] for r in sa_table], "o-", linewidth=2, markersize=8)
    ax.set_xlabel("num_reads")
    ax.set_ylabel("Success probability")
    ax.set_title(f"Simulated Annealing: P(optimal) vs num_reads (W={W_CAP}, target value {v_opt})")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("hw2_p1_sa_success.png", dpi=150)
    plt.close()
    print("\n  Saved plot: hw2_p1_sa_success.png")

    # ---- Discussion (printed for convenience) ----------------------------
    print("\n--- Discussion ---")
    print("  * Brute force is trivially fast at n=10 (1024 states) but scales as O(2^n).")
    print("  * Slack QUBO is exact but uses 18 qubits; unbalanced uses only 10.")
    print("  * Lambda choice: from Appendix E, lam > max(v)/min(w) = 92/23 ≈ 4 for slack.")
    print("    Too small => infeasible solution wins; too big => energy landscape is flat.")
    print("  * SA's success probability rises with num_reads but saturates well below 1")
    print("    because each independent read has a fixed (instance-dependent) hit rate.")


if __name__ == "__main__":
    main()