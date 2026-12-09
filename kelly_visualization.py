"""
so every number shown here matches the tables that script prints.

Figures (saved as PNGs in ./kelly_figures/):
    1_sample_paths.png   100 individual bankroll paths per strategy; ruined paths in red
    2_terminal_dist.png  histogram of final log-wealth X_N vs. the normal approximation
    3_ruin_timing.png    share of paths that have hit the ruin level by round n
    4_growth_vs_risk.png G(f), the L_N <= R_N <= a^lambda* bracket, and the growth/risk frontier
    5_convergence.png    Monte Carlo estimate of R_N settling down as paths accumulate
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy.optimize import brentq
from scipy.stats import norm, binom

# ---------------- Params ----------------
p, q = 0.55, 0.45
W0, a, N = 1000, 0.50, 100
FRACTIONS = {
    "Quarter Kelly": 0.025,
    "Half Kelly": 0.05,
    "Full Kelly": 0.10,
    "1.5 x Kelly": 0.15,
    "2 x Kelly": 0.20,
}
F_STAR = p - q
FIXED_BET = 100
LOG_A = np.log(a)

M = 200_000
CHUNK = 50_000
SEED = 42

# ----------- Visualization ----------------
N_SHOW = 100                          # individual paths drawn per panel
GRID_F = np.linspace(0.01, 0.30, 30)  # betting fractions for the growth/risk sweep
GRID_M = 50_000                       # paths per fraction in the sweep
OUT_DIR = "kelly_figures"
DPI = 600
SHOW = True                           # open figures in windows

COLORS = {
    "Quarter Kelly": "#2a9d8f",
    "Half Kelly": "#4c78a8",
    "Full Kelly": "#e9a600",
    "1.5 x Kelly": "#e4572e",
    "2 x Kelly": "#8b1e3f",
    "Fixed dollar": "#555555",
}
SURVIVE, RUINED = "#4c78a8", "#d62728"


# ---------------- Quantities ----------------
def G(f):
    return p * np.log(1 + f) + q * np.log(1 - f)

def sigma(f):
    return np.sqrt(p * q) * np.log((1 + f) / (1 - f))

def L_normal(f):
    return norm.cdf((LOG_A - N * G(f)) / (sigma(f) * np.sqrt(N)))

def phi(lam, f):
    return p * (1 + f) ** (-lam) + q * (1 - f) ** (-lam)

def upper_bound(f):
    if G(f) <= 0:
        return np.nan
    hi = 0.5
    while phi(hi, f) <= 1:
        hi *= 2
    try:
        lam_star = brentq(lambda lam: phi(lam, f) - 1, 1e-4, hi)
    except ValueError:
        return np.nan
    return a ** lam_star

def wilson(k, n, z=1.96):
    """Wilson 95% interval, sensible when count is 0 or tiny."""
    r = k / n
    denom = 1 + z**2 / n
    center = (r + z**2 / (2 * n)) / denom
    half = z * np.sqrt(r * (1 - r) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


# ---------------- Monte Carlo ----------------
def simulate():
    """Same draws as kelly_simulation.py. Keeps per-path 'ever ruined' flags,
    a few sample paths, and the ruin-by-round counts needed for the plots."""
    rng = np.random.default_rng(SEED)
    names = list(FRACTIONS) + ["Fixed dollar"]
    ever = {n: [] for n in names}
    ended = {n: [] for n in names}
    ruined_by_round = {n: np.zeros(N + 1) for n in names}
    paths = {}
    k_counts = np.zeros(N + 1)          # histogram of the number of wins K

    for c in range(M // CHUNK):
        win = rng.random((CHUNK, N)) < p
        k_counts += np.bincount(win.sum(axis=1), minlength=N + 1)

        for name, f in FRACTIONS.items():
            X = np.where(win, np.log(1 + f), np.log(1 - f)).cumsum(axis=1)
            ever[name].append(X.min(axis=1) <= LOG_A)
            ended[name].append(X[:, -1] <= LOG_A)
            ruined_by_round[name][1:] += (np.minimum.accumulate(X, axis=1) <= LOG_A).sum(axis=0)
            if c == 0:
                paths[name] = W0 * np.exp(np.hstack([np.zeros((N_SHOW, 1)), X[:N_SHOW]]))

        W = W0 + FIXED_BET * np.where(win, 1, -1).cumsum(axis=1)
        ever["Fixed dollar"].append(W.min(axis=1) <= a * W0)
        ended["Fixed dollar"].append(W[:, -1] <= a * W0)
        ruined_by_round["Fixed dollar"][1:] += (np.minimum.accumulate(W, axis=1) <= a * W0).sum(axis=0)
        if c == 0:
            paths["Fixed dollar"] = np.hstack([np.full((N_SHOW, 1), W0), W[:N_SHOW]])

    ever = {n: np.concatenate(v) for n, v in ever.items()}
    ended = {n: np.concatenate(v) for n, v in ended.items()}
    d_units = (1 - a) * W0 / FIXED_BET
    upper = {n: upper_bound(f) for n, f in FRACTIONS.items()}
    upper["Fixed dollar"] = (q / p) ** d_units        # classical infinite-horizon ruin probability
    return dict(names=names, ever=ever, ended=ended, paths=paths, upper=upper,
                ruined_by_round=ruined_by_round, k_counts=k_counts)

def simulate_grid():
    """Sweep f to get R_N(f) and L_N(f) as curves (fewer paths per f)."""
    rng = np.random.default_rng(SEED + 1)
    win = rng.random((GRID_M, N)) < p
    R, L = [], []
    for f in GRID_F:
        X = np.where(win, np.log(1 + f), np.log(1 - f)).cumsum(axis=1)
        R.append(np.mean(X.min(axis=1) <= LOG_A))
        L.append(np.mean(X[:, -1] <= LOG_A))
    return np.array(R), np.array(L)

# ---------------- Plot helpers ----------------
def dollar_axis(ax):
    ticks = [100, 250, 500, 1000, 2500, 5000, 10000]
    ax.set_yscale("log")
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_ylim(100, 10000)

def panel_title(name):
    if name in FRACTIONS:
        return f"{name}  (f = {FRACTIONS[name]:.3f})"
    return rf"Fixed \${FIXED_BET} per round"

def save(fig, filename):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print("saved", path)

# ---------------- Figure 1: sample paths ----------------
def fig_sample_paths(res):
    fig, axes = plt.subplots(
        3, 2,
        figsize=(6.5, 9.5),
        sharex=True,
        sharey=True
    )
    rounds = np.arange(N + 1)

    for ax, name in zip(axes.flat, res["names"]):
        W = res["paths"][name]
        ruined = (W <= a * W0).any(axis=1)
        Wp = np.where(W > 0, W, np.nan)          # log axis cannot show $0 or below
        if (~ruined).any():
            ax.plot(rounds, Wp[~ruined].T, color=SURVIVE, lw=0.8, alpha=0.35)
        if ruined.any():
            ax.plot(rounds, Wp[ruined].T, color=RUINED, lw=0.9, alpha=0.55)

        if name in FRACTIONS:
            typical = W0 * np.exp(rounds * G(FRACTIONS[name]))
        else:
            typical = W0 + FIXED_BET * (p - q) * rounds
        ax.plot(rounds, typical, color="black", lw=2)
        ax.axhline(a * W0, color="black", ls="--", lw=1.2)

        R = res["ever"][name].mean()
        ax.text(0.03, 0.04,
                f"ruined in these {N_SHOW}: {ruined.sum()}\n"
                f"$R_N$ over {M:,} paths: {R:.1%}",
                transform=ax.transAxes, va="bottom", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
        ax.set_title(panel_title(name), fontsize=11)
        ax.grid(alpha=0.25)
        dollar_axis(ax)

    for ax in axes[1]:
        ax.set_xlabel("round n")
    for ax in axes[:, 0]:
        ax.set_ylabel("bankroll $W_n$ (log scale)")

    handles = [
        Line2D(
            [], [], color=SURVIVE, lw=1.8, alpha=0.7,
            label="Path never hit ruin level"
        ),
        Line2D(
            [], [], color=RUINED, lw=1.8, alpha=0.8,
            label="Path hit ruin level at some round"
        ),
        Line2D(
            [], [], color="black", lw=2,
            label="Typical path (fixed dollar: expected)"
        ),
        Line2D(
            [], [], color="black", ls="--", lw=1.2,
            label="Ruin threshold: $500"
        ),
    ]

    fig.suptitle(
        "Kelly random walks: 100 simulated bankroll paths per strategy\n"
        f"Win probability = {p}, N = {N}, W0 = ${W0:,}",
        fontsize=15,
        y=0.985
    )

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
        fontsize=11,
        handlelength=2.5,
        columnspacing=2.0,
        labelspacing=1.0
    )

    # Reserve space for title and legend
    fig.tight_layout(
        rect=(0.02, 0.10, 0.98, 0.98),
        h_pad=2.0,
        w_pad=1.5
    )

    save(fig, "1_sample_paths.png")

# ---------------- Figure 2: terminal distribution ----------------
def fig_terminal_dist(res):
    """X_N depends only on K = number of wins, so the histogram has one exact bar
    per value of K (no binning artifacts)."""
    fig, axes = plt.subplots(
        3, 2,
        figsize=(6.5, 9.5)
    )
    ks = np.arange(N + 1)
    freq = res["k_counts"] / M

    for ax, name in zip(axes.flat, res["names"]):
        if name in FRACTIONS:
            f = FRACTIONS[name]
            u, d = np.log(1 + f), np.log(1 - f)
            step = u - d
            xs = ks * step + N * d                 # X_N for K wins
            thresh = LOG_A
            mu, sd = N * G(f), sigma(f) * np.sqrt(N)
            L_norm = L_normal(f)
            xlabel = r"final log-wealth $X_N=\ln(W_N/W_0)$"
        else:
            step = 2 * FIXED_BET
            xs = W0 + FIXED_BET * (2 * ks - N)     # W_N for K wins
            thresh = a * W0
            mu = W0 + N * FIXED_BET * (p - q)
            sd = 2 * FIXED_BET * np.sqrt(p * q * N)
            L_norm = norm.cdf((thresh - mu) / sd)
            xlabel = r"final bankroll $W_N$ (\$)"

        bad = xs <= thresh
        ax.bar(xs, freq / step, width=step, color=np.where(bad, RUINED, SURVIVE),
               edgecolor="white", linewidth=0.3)
        xx = np.linspace(mu - 4.5 * sd, mu + 4.5 * sd, 400)
        ax.plot(xx, norm.pdf(xx, mu, sd), color="black", lw=1.8)
        ax.axvline(thresh, color="black", ls="--", lw=1.2)
        ax.axvline(mu, color="black", ls=":", lw=1.2)

        L_exact = binom.cdf(np.flatnonzero(bad).max(), N, p) if bad.any() else 0.0
        L_sim = res["ended"][name].mean()
        ax.text(0.97, 0.97,
                f"$L_N$ simulated: {L_sim:.2%}\n"
                f"$L_N$ exact (binomial): {L_exact:.2%}\n"
                f"$L_N$ normal approx: {L_norm:.2%}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
        ax.set_xlim(mu - 4.5 * sd, mu + 4.5 * sd)
        ax.set_title(panel_title(name), fontsize=11)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("density")
        ax.grid(alpha=0.25)

    handles = [
        Line2D([], [], marker="s", ls="", color=SURVIVE, label="ends above ruin level"),
        Line2D([], [], marker="s", ls="", color=RUINED, label="ends at/below ruin level"),
        Line2D([], [], color="black", lw=1.8, label="normal approximation (24)"),
        Line2D([], [], color="black", ls="--", lw=1.2, label="ruin level"),
        Line2D([], [], color="black", ls=":", lw=1.2, label="mean"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle(f"Where {M:,} paths finish after N = {N} rounds", fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    save(fig, "2_terminal_dist.png")

# ---------------- Figure 3: ruin timing ----------------
def fig_ruin_timing(res):
    fig, ax = plt.subplots(figsize=(10, 6))
    rounds = np.arange(N + 1)
    for name in res["names"]:
        c = COLORS[name]
        share = res["ruined_by_round"][name] / M
        ax.plot(rounds, share, color=c, lw=3.2, label=name)
        U = res["upper"][name]
        if not np.isnan(U):
            ax.axhline(U, color=c, ls=":", lw=3.2, alpha=0.7)
    ax.plot([], [], color="grey", ls=":", label=r"upper bound $a^{\lambda^*}$ (fixed \$: classical)")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("round n")
    ax.set_ylabel("share of paths that have hit the ruin level by round n")
    ax.set_title(r"Ruin accumulates over time: the curve's endpoint is $R_N(f)$", fontsize=13)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, "3_ruin_timing.png")

# ---------------- Figure 4: growth vs risk ----------------

def fig_growth_vs_risk(res, grid_R, grid_L):
    names5 = list(FRACTIONS)
    fine = np.linspace(0.005, 0.30, 300)
    x_fine = fine / F_STAR
    x_grid = GRID_F / F_STAR
    U_fine = np.array([upper_bound(f) for f in fine])
    G_star = G(F_STAR)

    # ==========================================================
    # Figure 4a: Expected logarithmic growth
    # ==========================================================
    fig, ax = plt.subplots(figsize=(7, 5))

    delta = fine / F_STAR - 1

    ax.plot(
        x_fine, G(fine),
        color="black", lw=2,
        label=r"Exact $G(f)$"
    )

    ax.plot(
        x_fine, G_star * (1 - delta**2),
        color="tab:blue", ls="--", lw=1.8,
        label=r"Near-Kelly approximation"
    )

    ax.axhline(0, color="grey", lw=1)
    ax.axvline(1, color="grey", ls=":", lw=1)

    for name in names5:
        f = FRACTIONS[name]
        ax.scatter(
            f / F_STAR, G(f),
            s=80, color=COLORS[name],
            zorder=5, edgecolor="black"
        )

    ax.set_xlabel(r"Bet size as a multiple of Kelly, $f/f^*$")
    ax.set_ylabel(r"Expected log growth per round, $G(f)$")
    ax.set_title("Expected Logarithmic Growth", fontsize=14, pad=10)

    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower center")

    fig.tight_layout()
    save(fig, "4a_growth_rate.png")


    # ==========================================================
    # Figure 4b: Risk of ruin and theoretical bounds
    # ==========================================================
    fig, ax = plt.subplots(figsize=(7, 5))

    L_fine = L_normal(fine)

    ax.fill_between(
        x_fine, L_fine, U_fine,
        color="tab:purple", alpha=0.10,
        label="Bracket between the bounds"
    )

    ax.plot(
        x_fine, L_fine,
        color="tab:green", lw=1.8,
        label=r"Lower bound $L_N$ (normal approximation)"
    )

    ax.plot(
        x_fine, U_fine,
        color="tab:purple", lw=1.8,
        label=r"Upper bound $a^{\lambda^*}$"
    )

    lo, hi = wilson(grid_R * GRID_M, GRID_M)

    ax.fill_between(
        x_grid, lo, hi,
        color="black", alpha=0.15
    )

    ax.plot(
        x_grid, grid_R,
        color="black", lw=2,
        label=r"Simulated $R_N(f)$"
    )

    ax.plot(
        x_grid, grid_L,
        color="black", lw=1.5, ls="--",
        label=r"Simulated $L_N(f)$"
    )

    ax.axvline(1, color="grey", ls=":", lw=1)

    for name in names5:
        f = FRACTIONS[name]
        ax.scatter(
            f / F_STAR, res["ever"][name].mean(),
            s=80, color=COLORS[name],
            zorder=5, edgecolor="black"
        )

    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1.0)

    ax.set_xlabel(r"Bet size as a multiple of Kelly, $f/f^*$")
    ax.set_ylabel("Probability")
    ax.set_title("Risk of Ruin and Probability Bounds", fontsize=14, pad=10)

    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    fig.tight_layout()
    save(fig, "4b_risk_and_bounds.png")


    # ==========================================================
    # Figure 4c: Growth-risk frontier
    # ==========================================================
    fig, ax = plt.subplots(figsize=(7, 5))

    efficient = GRID_F <= F_STAR + 1e-9
    beyond = GRID_F >= F_STAR - 1e-9

    ax.plot(
        grid_R[efficient],
        G(GRID_F[efficient]) / G_star,
        color="tab:blue", lw=2.5,
        label=r"$f \leq f^*$: less bet = less risk"
    )

    ax.plot(
        grid_R[beyond],
        G(GRID_F[beyond]) / G_star,
        color=RUINED, lw=2.5, ls="--",
        label=r"$f > f^*$: more risk AND less growth"
    )

    for name in names5:
        f = FRACTIONS[name]
        r = res["ever"][name].mean()
        g = G(f) / G_star

        ax.scatter(
            r, g,
            s=90, color=COLORS[name],
            zorder=5, edgecolor="black"
        )

        ax.annotate(
            name, (r, g),
            textcoords="offset points",
            xytext=(8, -4),
            fontsize=10
        )

    ax.axhline(0, color="grey", lw=1)

    ax.set_xlim(-0.02, 0.9)
    ax.set_ylim(-0.3, 1.12)

    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))

    ax.set_xlabel(r"Simulated risk of ruin, $R_N(f)$")
    ax.set_ylabel(r"Share of Kelly's growth, $G(f)/G(f^*)$")
    ax.set_title("Growth-Risk Frontier", fontsize=14, pad=10)

    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right", fontsize=9)

    fig.tight_layout()
    save(fig, "4c_growth_risk_frontier.png")

# ---------------- Figure 5: convergence of estimate ----------------
def fig_convergence(res):
    fig, axes = plt.subplots(
        3, 2,
        figsize=(6.5, 9.5),
        sharex=True,
        sharey=True
    )
    idx = np.unique(np.geomspace(50, M, 300).astype(int))

    for ax, name in zip(axes.flat, res["names"]):
        flags = res["ever"][name]
        k = np.cumsum(flags)[idx - 1]
        est = k / idx
        lo, hi = wilson(k, idx)
        c = COLORS[name]
        ax.fill_between(idx, lo, hi, color=c, alpha=0.25)
        ax.plot(idx, est, color=c, lw=2)
        ax.axhline(flags.mean(), color="black", ls="--", lw=1)

        U = res["upper"][name]
        if not np.isnan(U):
            ax.axhline(U, color="tab:purple", ls=":", lw=1.8)
        if name in FRACTIONS:
            ax.axhline(L_normal(FRACTIONS[name]), color="tab:green", ls=":", lw=1.8)

        ax.set_xscale("log")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
        ax.set_title(panel_title(name), fontsize=11)
        ax.grid(alpha=0.25)

    for ax in axes[1]:
        ax.set_xlabel("number of simulated paths")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"running estimate of $R_N$")

    handles = [
        Line2D([], [], color="grey", lw=2, label="running estimate (95% band)"),
        Line2D([], [], color="black", ls="--", lw=1, label=f"estimate with all {M:,} paths"),
        Line2D([], [], color="tab:green", ls=":", lw=1.8, label=r"lower bound $L_N$ (normal)"),
        Line2D([], [], color="tab:purple", ls=":", lw=1.8, label=r"upper bound $a^{\lambda^*}$ (fixed \$: classical)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Monte Carlo convergence of the risk-of-ruin estimate", fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    save(fig, "5_convergence.png")

# ---------------- Main ----------------
def main():
    print(f"Simulating {M:,} paths per strategy (seed={SEED}) ...")
    res = simulate()
    print(f"Sweeping {len(GRID_F)} betting fractions ({GRID_M:,} paths each) ...")
    grid_R, grid_L = simulate_grid()

    fig_sample_paths(res)
    fig_terminal_dist(res)
    fig_ruin_timing(res)
    fig_growth_vs_risk(res, grid_R, grid_L)
    fig_convergence(res)

    if SHOW:
        plt.show()

if __name__ == "__main__":
    main()