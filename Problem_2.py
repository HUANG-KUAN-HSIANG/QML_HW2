"""
HW2 - Problem 2: Max-Cut with QAOA
===================================

Generate an 8-node random graph with student-ID seed, brute-force the
exact Max-Cut, plot the p=1 QAOA energy landscape, run QAOA at
p = 1, 2, 3, 4 with multi-start optimization, and compare against
simulated annealing.

Required packages:
    pip install pennylane networkx scipy matplotlib dwave-ocean-sdk
"""

import time
from itertools import product

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.optimize import minimize

import pennylane as qml
from pennylane import numpy as pnp        # PennyLane's autograd-aware numpy

import dimod
import neal


# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------
seed = 8103056
np.random.seed(seed)


# -----------------------------------------------------------------------------
# (a) Build the student-specific random graph
# -----------------------------------------------------------------------------
G = nx.gnp_random_graph(n=8, p=0.5, seed=seed)
edges = list(G.edges())
N_QUBITS = G.number_of_nodes()
N_EDGES  = G.number_of_edges()
print(f"Graph: {N_QUBITS} nodes, {N_EDGES} edges")
print(f"Edges: {edges}")


def visualize_graph():
    fig, ax = plt.subplots(figsize=(6, 5))
    pos = nx.spring_layout(G, seed=seed)
    nx.draw(G, pos, with_labels=True, node_color="lightblue",
            node_size=600, font_size=12, ax=ax)
    ax.set_title(f"Random graph (seed={seed}): {N_QUBITS} nodes, {N_EDGES} edges")
    plt.tight_layout()
    plt.savefig("hw2_p2_graph.png", dpi=150)
    plt.close()


# -----------------------------------------------------------------------------
# (a) Brute-force Max-Cut
# -----------------------------------------------------------------------------
def cut_size(z, edge_list):
    """Number of edges crossing the partition for spin vector z in {-1,+1}^n."""
    return sum(1 for (i, j) in edge_list if z[i] != z[j])


def brute_force_maxcut():
    best_cut = -1
    best_partitions = []
    for x in product([0, 1], repeat=N_QUBITS):
        z = np.array([1 if xi == 0 else -1 for xi in x])
        c = cut_size(z, edges)
        if c > best_cut:
            best_cut, best_partitions = c, [x]
        elif c == best_cut:
            best_partitions.append(x)
    return best_cut, best_partitions


# -----------------------------------------------------------------------------
# (b)(c) QAOA circuit
# -----------------------------------------------------------------------------
# Cost Hamiltonian: H_C = -1/2 sum_{(i,j) in E} Z_i Z_j  (constant dropped)
#   minimizing <H_C> maximizes the cut.
H_C = qml.Hamiltonian(
    [-0.5] * N_EDGES,
    [qml.PauliZ(i) @ qml.PauliZ(j) for (i, j) in edges],
)

dev = qml.device("default.qubit", wires=N_QUBITS)


def qaoa_circuit(params):
    """One QAOA ansatz with depth p inferred from len(params)//2."""
    p = len(params) // 2
    gammas = params[:p]
    betas  = params[p:]

    # Initial state |+>^n
    for w in range(N_QUBITS):
        qml.Hadamard(wires=w)

    # p alternating layers
    for layer in range(p):
        # Cost layer: exp(-i * gamma * H_C) = prod over edges of exp(i*gamma/2 * Z_i Z_j)
        # qml.IsingZZ(theta) implements exp(-i*theta/2 * Z⊗Z), so use theta = -gamma.
        for (i, j) in edges:
            qml.IsingZZ(-gammas[layer], wires=[i, j])
        # Mixer layer: exp(-i * beta * sum X_i) = prod RX(2*beta)
        for w in range(N_QUBITS):
            qml.RX(2 * betas[layer], wires=w)


@qml.qnode(dev, interface="autograd")
def cost_qnode(params):
    qaoa_circuit(params)
    return qml.expval(H_C)


@qml.qnode(dev, interface="autograd")
def probs_qnode(params):
    qaoa_circuit(params)
    return qml.probs(wires=list(range(N_QUBITS)))


# -----------------------------------------------------------------------------
# (b) p = 1 energy landscape
# -----------------------------------------------------------------------------
def plot_p1_landscape(grid_size=50):
    gammas = np.linspace(0, 2 * np.pi, grid_size)
    betas  = np.linspace(0, np.pi,    grid_size)
    F = np.zeros((grid_size, grid_size))
    for i, g in enumerate(gammas):
        for j, b in enumerate(betas):
            F[i, j] = float(cost_qnode(pnp.array([g, b], requires_grad=False)))

    # Convert <H_C> to expected cut for plotting clarity:
    #   <C> = N_EDGES/2 + <H_C>        (because H_C = -1/2 sum ZZ)
    expected_cut = N_EDGES / 2 + F

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.imshow(
        expected_cut,
        extent=[0, np.pi, 0, 2 * np.pi],
        origin="lower",
        aspect="auto",
        cmap="viridis",
    )
    plt.colorbar(im, ax=ax, label=r"Expected cut $\langle C \rangle$")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$\gamma$")
    ax.set_title(r"QAOA $p=1$ landscape: $\langle C(\gamma,\beta) \rangle$")

    # Mark the best point on the grid
    idx = np.unravel_index(np.argmax(expected_cut), expected_cut.shape)
    g_star, b_star = gammas[idx[0]], betas[idx[1]]
    ax.plot(b_star, g_star, "r*", markersize=18,
            label=f"max at γ={g_star:.2f}, β={b_star:.2f}")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("hw2_p2_landscape.png", dpi=150)
    plt.close()
    return g_star, b_star, float(expected_cut[idx])


# -----------------------------------------------------------------------------
# (c) QAOA at depths p = 1, 2, 3, 4 with multi-start
# -----------------------------------------------------------------------------
def run_qaoa(p, n_starts=10, maxiter=400):
    """Multi-start COBYLA: MAXIMIZE <H_C>  (i.e. MINIMIZE -<H_C>).

    With H_C = -1/2 sum Z_iZ_j, we have <C> = |E|/2 + <H_C>, so maximising
    <H_C> maximises the expected cut.  scipy.minimize only minimises, so we
    pass the negated cost and flip the sign back when returning.
    """
    best = {"neg_cost": np.inf, "params": None}  # store -<H_C>; smaller = better
    for trial in range(n_starts):
        x0 = np.concatenate([
            np.random.uniform(0, 2 * np.pi, p),  # gammas
            np.random.uniform(0, np.pi,     p),  # betas
        ])
        res = minimize(
            lambda v: -float(cost_qnode(pnp.array(v, requires_grad=False))),
            x0,
            method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": 0.3},
        )
        if res.fun < best["neg_cost"]:
            best["neg_cost"] = float(res.fun)
            best["params"]   = res.x
    # Flip sign back so callers see the actual <H_C>.
    return best["params"], -best["neg_cost"]


def best_sample_cut(params, n_top=64):
    """Inspect the top-n_top most likely bitstrings, return the best cut found."""
    probs = probs_qnode(pnp.array(params, requires_grad=False))
    probs = np.asarray(probs)
    sorted_idx = np.argsort(probs)[::-1][:n_top]
    best_c, best_bits = -1, None
    for idx in sorted_idx:
        bits = [(idx >> i) & 1 for i in range(N_QUBITS)]
        z = np.array([1 if b == 0 else -1 for b in bits])
        c = cut_size(z, edges)
        if c > best_c:
            best_c, best_bits = c, bits
    return best_c, best_bits


# -----------------------------------------------------------------------------
# (d) Simulated annealing baseline
# -----------------------------------------------------------------------------
def maxcut_qubo():
    """QUBO for max-cut: maximize sum (x_i + x_j - 2 x_i x_j) over edges
       => minimize  Q[i,i] = -deg(i),  Q[i,j] = +2 for each edge."""
    Q = {(i, i): 0 for i in range(N_QUBITS)}
    for (i, j) in edges:
        Q[(i, i)] -= 1
        Q[(j, j)] -= 1
        a, b = (i, j) if i < j else (j, i)
        Q[(a, b)] = Q.get((a, b), 0) + 2
    return Q


def run_sa(num_reads=1000):
    Q = maxcut_qubo()
    bqm = dimod.BQM.from_qubo(Q)
    t0 = time.time()
    res = neal.SimulatedAnnealingSampler().sample(
        bqm, num_reads=num_reads, seed=seed
    )
    t = time.time() - t0
    best = res.first.sample
    z = np.array([1 if best[i] == 0 else -1 for i in range(N_QUBITS)])
    return cut_size(z, edges), t


# =============================================================================
# Main
# =============================================================================
def main():
    print("=" * 72)
    print("Problem 2: Max-Cut with QAOA  (seed =", seed, ")")
    print("=" * 72)

    visualize_graph()
    print("Saved: hw2_p2_graph.png")

    # ---- (a) Brute force ----
    print("\n--- (a) Brute force ---")
    t0 = time.time()
    opt_cut, opt_partitions = brute_force_maxcut()
    t_bf = time.time() - t0
    print(f"  Optimal cut value : {opt_cut}")
    print(f"  # optimal partitions : {len(opt_partitions)}")
    print(f"  One optimal bit-assignment : {opt_partitions[0]}")
    print(f"  Time : {t_bf:.4f} s")

    # ---- (b) p=1 landscape ----
    print("\n--- (b) p=1 energy landscape ---")
    t0 = time.time()
    g_star, b_star, c_star = plot_p1_landscape(grid_size=50)
    t_land = time.time() - t0
    print(f"  Grid maximum: γ={g_star:.4f}, β={b_star:.4f}, "
          f"<C>={c_star:.4f} (optimum cut = {opt_cut})")
    print(f"  Time : {t_land:.2f} s")
    print("  Saved: hw2_p2_landscape.png")

    # ---- (c) QAOA at p = 1..4 ----
    print("\n--- (c) QAOA at depths p = 1..4 ---")
    qaoa_results = []
    for p in [1, 2, 3, 4]:
        t0 = time.time()
        params, cost_val = run_qaoa(p, n_starts=10, maxiter=400)
        cut_found, bits = best_sample_cut(params, n_top=64)
        # Expected cut from <H_C>:  <C> = N_EDGES/2 + <H_C>
        expected_cut = N_EDGES / 2 + cost_val
        t = time.time() - t0
        ratio = cut_found / opt_cut
        qaoa_results.append({
            "p": p, "cut": cut_found, "ratio": ratio,
            "expected_cut": expected_cut, "params": params, "time": t,
        })
        print(f"  p={p}: best sample cut={cut_found} ({ratio:.3f}), "
              f"<C>={expected_cut:.3f}, time={t:.1f}s")
        print(f"      γ = {np.array2string(np.array(params[:p]), precision=3)}")
        print(f"      β = {np.array2string(np.array(params[p:]), precision=3)}")

    # ---- (d) Simulated annealing ----
    print("\n--- (d) Simulated annealing ---")
    sa_cut, t_sa = run_sa(num_reads=1000)
    print(f"  SA cut = {sa_cut}, ratio = {sa_cut/opt_cut:.3f}, time = {t_sa:.3f}s")

    # ---- Comparison table ----
    print("\n--- Comparison ---")
    print(f"  {'Method':<22} {'Best cut':>9} {'Ratio':>8} {'Time(s)':>9}")
    print("  " + "-" * 50)
    print(f"  {'Brute force':<22} {opt_cut:>9} {1.0:>8.3f} {t_bf:>9.4f}")
    print(f"  {'Sim. annealing':<22} {sa_cut:>9} {sa_cut/opt_cut:>8.3f} {t_sa:>9.4f}")
    for r in qaoa_results:
        print(f"  {'QAOA p='+str(r['p']):<22} {r['cut']:>9} "
              f"{r['ratio']:>8.3f} {r['time']:>9.4f}")

    # ---- Final summary plot: ratio vs depth ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([r["p"] for r in qaoa_results],
            [r["ratio"] for r in qaoa_results],
            "o-", linewidth=2, markersize=8, label="QAOA")
    ax.axhline(1.0, color="green", linestyle="--", label="Optimum")
    ax.axhline(sa_cut / opt_cut, color="red", linestyle=":", label="SA")
    ax.set_xlabel("QAOA depth p")
    ax.set_ylabel("Approximation ratio")
    ax.set_title("QAOA approximation ratio vs depth")
    ax.set_xticks([r["p"] for r in qaoa_results])
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("hw2_p2_ratio_vs_p.png", dpi=150)
    plt.close()
    print("  Saved: hw2_p2_ratio_vs_p.png")

    print("\n--- Discussion ---")
    print("  * The p=1 landscape shows clear (γ, β) periodicities; if it has only")
    print("    one global basin, COBYLA finds it reliably from random starts.")
    print("  * Approximation ratio generally improves with depth p, but each extra")
    print("    layer doubles the parameter space and worsens optimizer cost.")
    print("  * SA on this 8-node graph easily finds the optimum; QAOA at small p")
    print("    is competitive but not yet superior for instances of this size.")


if __name__ == "__main__":
    main()