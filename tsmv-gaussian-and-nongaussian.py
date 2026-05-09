"""
Continuous-Variable Quantum Teleportation Simulation
Based on: Braunstein & Kimble, PRL 80, 869 (1998)

4-Mode System:
  Mode 0 : Input state
  Mode 1 : Alice's half of EPR pair
  Mode 2 : Bob's half of EPR pair
  Mode 3 : Environment (vacuum bath for detector inefficiency)

Input states tested:
  - Coherent state |α⟩
  - Cat state  (|α⟩ + |−α⟩) / √(2 + 2 e^{-2|α|²})
  - Single-photon Fock state |1⟩
  - Squeezed vacuum state S(ξ)|0⟩

Dependencies: qutip, numpy, matplotlib
"""

from qutip import ptrace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import warnings
warnings.filterwarnings("ignore")
import qutip as qt

# ══════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════
N = 10               # Fock-space truncation (N^4 = 10000 total dim)
ALPHA = 1.0 + 0.0j  # Coherent / cat state amplitude
R_SQ = 1.0          # Squeezing parameter for TMSV
ETA = 1.0           # Detector efficiency
R_HOMODYNE = 1.0     # Squeezing for homodyne approximation
XVEC = np.linspace(-4, 4, 150)

print("=" * 60)
print("  CV QUANTUM TELEPORTATION (Braunstein & Kimble 1998)")
print("=" * 60)
print(f"\n  Fock dim N={N}  |  Hilbert space = {N**4}")
print(f"  α={ALPHA}  |  r={R_SQ}  |  η={ETA}")


# ══════════════════════════════════════════
# 1. INPUT STATE DEFINITIONS
# ══════════════════════════════════════════

def make_coherent(alpha=ALPHA, N_dim=N):
    """Coherent state |α⟩."""
    return qt.coherent(N_dim, alpha)


def make_cat_state(alpha=ALPHA, N_dim=N):
    """
    Even cat state: (|α⟩ + |−α⟩) / normalisation.
    Exhibits Wigner negativity — a key non-Gaussian quantum feature.
    """
    psi = qt.coherent(N_dim, alpha) + qt.coherent(N_dim, -alpha)
    return psi.unit()


def make_fock1(N_dim=N):
    """Single-photon Fock state |1⟩."""
    return qt.fock(N_dim, 1)


def make_squeezed(xi=0.3, N_dim=N):
    """Squeezed vacuum S(ξ)|0⟩."""
    return qt.squeeze(N_dim, xi) * qt.fock(N_dim, 0)


# Dictionary of input states: name → (ket, is_gaussian_for_analytical_F)
INPUT_STATES = {
    "Coherent |α⟩":      (make_coherent(),      True),
    "Cat (|α⟩+|−α⟩)":    (make_cat_state(1.5),  False),
    "Fock |1⟩":           (make_fock1(),         False),
    "Squeezed S(0.3)|0⟩": (make_squeezed(0.3),  True),
}

# ══════════════════════════════════════════
# 2. BUILD OPERATORS & SHARED RESOURCES
# ══════════════════════════════════════════
print("\n[1] Building 4-mode operators …")
I_N = qt.qeye(N)
a0    = qt.tensor(qt.destroy(N), I_N, I_N, I_N)
a1    = qt.tensor(I_N, qt.destroy(N), I_N, I_N)
a2    = qt.tensor(I_N, I_N, qt.destroy(N), I_N)
a_env = qt.tensor(I_N, I_N, I_N, qt.destroy(N))

# TMSV operator (shared for all input states)
print("[2] Building TMSV operator …")
TMSV_op = (R_SQ * (a1.dag() * a2.dag() - a1 * a2)).expm()

# Beam splitter operators (shared)
theta_5050 = np.pi / 4
BS_Alice = (theta_5050 * (a0.dag() * a1 - a0 * a1.dag())).expm()

theta_loss = np.arccos(np.sqrt(ETA))
BS_loss = (theta_loss * (a0.dag() * a_env - a0 * a_env.dag())).expm()

# Homodyne approximate eigenstates
approx_x0 = qt.squeeze(N, R_HOMODYNE) * qt.basis(N, 0)
approx_p0 = qt.squeeze(N, -R_HOMODYNE) * qt.basis(N, 0)
proj_00 = qt.tensor(qt.ket2dm(approx_p0), qt.ket2dm(approx_x0), qt.qeye(N))

# EPR reduced state (same for all inputs)
vac4 = qt.tensor(qt.basis(N, 0), qt.basis(N, 0), qt.basis(N, 0), qt.basis(N, 0))
psi_epr_only = TMSV_op * vac4
rho_alice_epr = qt.ket2dm(psi_epr_only).ptrace(1)
rho_bob_epr   = qt.ket2dm(psi_epr_only).ptrace(2)

print("  ✓ Shared operators built")

# Analytical fidelity for Gaussian inputs
F_analytical_coherent = 1.0 / (1.0 + np.exp(-2 * R_SQ))
print(f"\n  Analytical F (coherent, ideal η=1) = {F_analytical_coherent:.4f}")
print(f"  Classical limit                    = 0.5000")


# ══════════════════════════════════════════
# 3. TELEPORTATION PROTOCOL FUNCTION
# ══════════════════════════════════════════

def _fidelity_scan(rho_sys, rho_target, n_grid=5):
    """
    Average teleportation fidelity over a grid of Alice's measurement outcomes.
    For each (x_m, p_m) Bob applies D(√2·x_m − i√2·p_m) correction.
    """
    xgrid = np.linspace(-2, 2, n_grid)
    F_sum, P_sum = 0.0, 0.0
    for x_m in xgrid:
        for p_m in xgrid:
            D_x = qt.displace(N, x_m)
            D_p = qt.displace(N, 1j * p_m)
            meas_x = D_x * approx_x0
            meas_p = D_p * approx_p0
            proj = qt.tensor(qt.ket2dm(meas_p), qt.ket2dm(meas_x), qt.qeye(N))
            rho_proj = proj * rho_sys * proj.dag()
            prob = rho_proj.tr().real
            if prob < 1e-15:
                continue
            rho_bob = (rho_proj/prob).ptrace(2)
            beta = -np.sqrt(2) * x_m + 1j * np.sqrt(2) * p_m
            D_corr = qt.displace(N, beta)
            rho_bob_corr = D_corr * rho_bob * D_corr.dag()
            fid = qt.fidelity(rho_target, rho_bob_corr) ** 2
            F_sum += prob * fid
            P_sum += prob
    return F_sum / P_sum if P_sum > 1e-15 else 0.0


def run_teleportation(psi_input, label="State"):
    """
    Run the full BK teleportation protocol for a given input state.
    Fidelity computed by averaging over Alice's measurement outcomes
    with Bob's conditional displacement correction.
    """
    print(f"\n  ── Teleporting: {label} ──")
    rho_in = qt.ket2dm(psi_input)

    # Build initial 4-mode state and run protocol
    psi_initial = qt.tensor(psi_input, qt.basis(N, 0), qt.basis(N, 0), qt.basis(N, 0))
    psi_entangled = TMSV_op * psi_initial
    psi_after_BS = BS_Alice * psi_entangled
    psi_lossy = BS_loss * psi_after_BS
    rho_system = qt.ket2dm(psi_lossy).ptrace([0, 1, 2])

    # --- Average fidelity via measurement scan ---
    fidelity = _fidelity_scan(rho_system, rho_in)
    print(f"    F_avg = {fidelity:.4f}")

    # --- Single-outcome Bob state for Wigner plots (x=0, p=0) ---
    rho_proj = proj_00 * rho_system * proj_00.dag()
    prob = rho_proj.tr().real
    if prob > 1e-12:
        rho_bob_raw = (rho_proj / prob).ptrace(2)
    else:
        rho_bob_raw = rho_system.ptrace(2)
    # For (0,0) outcome: D(0) = I, so corrected = raw

    # --- Observables ---
    obs_in  = _obs(rho_in)
    obs_bob = _obs(rho_bob_raw)

    return {
        "label": label,
        "rho_input": rho_in,
        "rho_bob": rho_bob_raw,
        "fidelity": fidelity,
        "obs_input": obs_in,
        "obs_bob": obs_bob,
    }


def _obs(rho):
    """Compute quadrature observables for a single-mode state."""
    n = rho.shape[0]
    a = qt.destroy(n)
    X = (a + a.dag()) / 2
    P = -1j * (a - a.dag()) / 2
    mx = qt.expect(X, rho).real
    vx = (qt.expect(X*X, rho) - mx**2).real
    mp = qt.expect(P, rho).real
    vp = (qt.expect(P*P, rho) - mp**2).real
    pur = (rho * rho).tr().real
    nm = qt.expect(a.dag() * a, rho).real
    return dict(mean_x=mx, var_x=vx, mean_p=mp, var_p=vp, purity=pur, n_mean=nm)


# ══════════════════════════════════════════
# 4. PSSV TELEPORTATION (non-Gaussian resource)
# ══════════════════════════════════════════

def run_teleportation_pssv(psi_input, label="State"):
    """Run teleportation with photon-subtracted TMSV resource."""
    print(f"\n  ── PSSV Teleporting: {label} ──")
    rho_in = qt.ket2dm(psi_input)

    psi_initial = qt.tensor(psi_input, qt.basis(N, 0), qt.basis(N, 0), qt.basis(N, 0))
    psi_entangled = TMSV_op * psi_initial

    # Photon subtraction on Alice's EPR mode
    psi_sub = a1 * psi_entangled
    norm_sub = psi_sub.norm()
    if norm_sub < 1e-12:
        print("    ⚠ Zero norm after subtraction")
        return None

    psi_sub = psi_sub / norm_sub
    psi_sub_BS = BS_Alice * psi_sub
    psi_sub_lossy = BS_loss * psi_sub_BS
    rho_sub_system = qt.ket2dm(psi_sub_lossy).ptrace([0, 1, 2])

    # Average fidelity via measurement scan
    fidelity = _fidelity_scan(rho_sub_system, rho_in)
    print(f"    F_PSSV_avg = {fidelity:.4f}")

    # Single-outcome Bob state for Wigner plot
    rho_proj = proj_00 * rho_sub_system * proj_00.dag()
    prob = rho_proj.tr().real
    if prob > 1e-12:
        rho_bob = (rho_proj / prob).ptrace(2)
    else:
        rho_bob = rho_sub_system.ptrace(2)

    return {"label": label, "fidelity": fidelity, "rho_bob": rho_bob}


# ══════════════════════════════════════════
# 5. RUN PROTOCOL FOR ALL INPUT STATES
# ══════════════════════════════════════════
print("\n" + "=" * 60)
print("  RUNNING TELEPORTATION FOR ALL INPUT STATES")
print("=" * 60)

results_tmsv = {}
results_pssv = {}

for name, (psi, _) in INPUT_STATES.items():
    results_tmsv[name] = run_teleportation(psi, label=name)
    results_pssv[name] = run_teleportation_pssv(psi, label=name)

# ══════════════════════════════════════════
# 6. PRINT SUMMARY TABLE
# ══════════════════════════════════════════
print("\n" + "=" * 60)
print("  FIDELITY SUMMARY")
print("=" * 60)
print(f"  {'Input State':<22s}  {'F_TMSV':>8s}  {'F_PSSV':>8s}  {'Classical':>9s}")
print(f"  {'─'*22}  {'─'*8}  {'─'*8}  {'─'*9}")
for name in INPUT_STATES:
    ft = results_tmsv[name]["fidelity"]
    fp = results_pssv[name]["fidelity"] if results_pssv[name] else 0.0
    print(f"  {name:<22s}  {ft:8.4f}  {fp:8.4f}  {'0.5000':>9s}")
print(f"\n  Analytical (coherent, η=1): {F_analytical_coherent:.4f}")

# ══════════════════════════════════════════
# 7. OBSERVABLES PRINTOUT
# ══════════════════════════════════════════
print("\n" + "=" * 60)
print("  OBSERVABLES")
print("=" * 60)

for name, res in results_tmsv.items():
    oi = res["obs_input"]
    ob = res["obs_bob"]
    print(f"\n  ── {name} ──")
    print(f"  Input:  ⟨x⟩={oi['mean_x']:+.3f}  Var(x)={oi['var_x']:.3f}"
          f"  ⟨p⟩={oi['mean_p']:+.3f}  Var(p)={oi['var_p']:.3f}"
          f"  Pur={oi['purity']:.3f}  ⟨n⟩={oi['n_mean']:.3f}")
    print(f"  Bob  :  ⟨x⟩={ob['mean_x']:+.3f}  Var(x)={ob['var_x']:.3f}"
          f"  ⟨p⟩={ob['mean_p']:+.3f}  Var(p)={ob['var_p']:.3f}"
          f"  Pur={ob['purity']:.3f}  ⟨n⟩={ob['n_mean']:.3f}")


# ══════════════════════════════════════════
# 8. FIGURES
# ══════════════════════════════════════════
print("\n[8] Generating figures …")


def plot_wigner(ax, rho, title=""):
    W = qt.wigner(rho, XVEC, XVEC)
    wmax = max(abs(W.min()), abs(W.max()), 1e-10)
    norm = TwoSlopeNorm(vmin=-wmax, vcenter=0, vmax=wmax)
    im = ax.contourf(XVEC, XVEC, W, 60, cmap="RdBu_r", norm=norm)
    ax.set_xlabel("x", fontsize=8)
    ax.set_ylabel("p", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# ── Fig 1: Input vs Bob output for each state ──
n_states = len(INPUT_STATES)
fig1, axes1 = plt.subplots(2, n_states, figsize=(4.5 * n_states, 8))
fig1.suptitle("Wigner Functions: Input (top) vs Bob's Output (bottom)",
              fontsize=13, fontweight="bold")

for i, (name, res) in enumerate(results_tmsv.items()):
    plot_wigner(axes1[0, i], res["rho_input"], f"Input: {name}")
    plot_wigner(axes1[1, i], res["rho_bob"], f"Bob out: {name}")
fig1.tight_layout()

# ── Fig 2: EPR resource states ──
fig2, axes2 = plt.subplots(1, 2, figsize=(9, 4))
fig2.suptitle("Entangled Resource: TMSV Reduced States",
              fontsize=12, fontweight="bold")
plot_wigner(axes2[0], rho_alice_epr, "Alice EPR mode\n(TMSV reduced)")
plot_wigner(axes2[1], rho_bob_epr,   "Bob EPR mode\n(TMSV reduced)")
fig2.tight_layout()

# ── Fig 3: Fidelity comparison bar chart ──
fig3, ax3 = plt.subplots(figsize=(10, 5))
fig3.suptitle("Teleportation Fidelity: TMSV vs PSSV",
              fontsize=12, fontweight="bold")

names = list(INPUT_STATES.keys())
x = np.arange(len(names))
w = 0.3
f_tmsv = [results_tmsv[n]["fidelity"] for n in names]
f_pssv = [results_pssv[n]["fidelity"] if results_pssv[n] else 0.0 for n in names]

bars1 = ax3.bar(x - w/2, f_tmsv, w, label="TMSV", color="#2196F3", alpha=0.85)
bars2 = ax3.bar(x + w/2, f_pssv, w, label="PSSV", color="#E91E63", alpha=0.85)
ax3.axhline(0.5, color="gray", ls="--", lw=1.5, label="Classical limit")
ax3.axhline(F_analytical_coherent, color="#4CAF50", ls=":", lw=1.5,
            label=f"Analytical (coherent) = {F_analytical_coherent:.3f}")
ax3.set_xticks(x)
ax3.set_xticklabels(names, fontsize=9)
ax3.set_ylabel("Fidelity F")
ax3.set_ylim(0, 1.05)
ax3.legend(fontsize=9)

for bar, f in zip(bars1, f_tmsv):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f"{f:.3f}", ha="center", fontsize=8, fontweight="bold")
for bar, f in zip(bars2, f_pssv):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f"{f:.3f}", ha="center", fontsize=8, fontweight="bold")
fig3.tight_layout()

# ── Fig 4: Observables comparison ──
fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(12, 5))
fig4.suptitle("Observables: Input vs Teleported (TMSV)",
              fontsize=12, fontweight="bold")

labels_obs = names
x = np.arange(len(labels_obs))
w = 0.18

vx_in  = [results_tmsv[n]["obs_input"]["var_x"] for n in names]
vx_bob = [results_tmsv[n]["obs_bob"]["var_x"] for n in names]
vp_in  = [results_tmsv[n]["obs_input"]["var_p"] for n in names]
vp_bob = [results_tmsv[n]["obs_bob"]["var_p"] for n in names]

ax4a.bar(x - 1.5*w, vx_in,  w, label="Var(x) input", color="#1565C0", alpha=0.85)
ax4a.bar(x - 0.5*w, vx_bob, w, label="Var(x) Bob",   color="#42A5F5", alpha=0.85)
ax4a.bar(x + 0.5*w, vp_in,  w, label="Var(p) input", color="#AD1457", alpha=0.85)
ax4a.bar(x + 1.5*w, vp_bob, w, label="Var(p) Bob",   color="#EC407A", alpha=0.85)
ax4a.axhline(0.25, color="gray", ls="--", lw=1, label="Shot noise")
ax4a.set_xticks(x)
ax4a.set_xticklabels(labels_obs, rotation=15, ha="right", fontsize=8)
ax4a.set_ylabel("Variance")
ax4a.set_title("Quadrature Variances")
ax4a.legend(fontsize=7, ncol=2)

n_in  = [results_tmsv[n]["obs_input"]["n_mean"] for n in names]
n_bob = [results_tmsv[n]["obs_bob"]["n_mean"] for n in names]
ax4b.bar(x - w/2, n_in,  w, label="Input ⟨n⟩", color="#1565C0", alpha=0.85)
ax4b.bar(x + w/2, n_bob, w, label="Bob ⟨n⟩",   color="#6A1B9A", alpha=0.85)
ax4b.set_xticks(x)
ax4b.set_xticklabels(labels_obs, rotation=15, ha="right", fontsize=8)
ax4b.set_ylabel("⟨n⟩")
ax4b.set_title("Mean Photon Number")
ax4b.legend(fontsize=9)
fig4.tight_layout()

plt.show()
print("\n[Done]")
