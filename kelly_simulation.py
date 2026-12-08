"""
Monte Carlo.

Game: even-money bets won with probability p. Each round the gambler wagers a
fixed fraction f of the current bankroll, for N rounds. The bankroll is
"ruined" if it is ever at or below a * W0.

For every simulated path we record
    ever  : did the bankroll reach the ruin level at ANY round?  -> estimates R_N(f)
    ended : was the bankroll at or below the ruin level AT ROUND N? -> estimates L_N(f)
We simulate all N rounds on every path (no early stopping), so "ended" is defined.
The probability of "ever" is the same whether or not play stops at ruin.
"""
import csv
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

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

# ------------- Settings ----------------
M = 200_000
CHUNK = 50_000
SEED = 42


# ---------------- Quantities ----------------
def G(f):
    return p * np.log(1 + f) + q * np.log(1 - f)

def sigma(f):
    return np.sqrt(p * q) * np.log((1 + f) / (1 - f))

def L_normal(f):
    return norm.cdf((np.log(a) - N * G(f)) / (sigma(f) * np.sqrt(N)))

def phi(lam, f):
    return p * (1 + f) ** (-lam) + q * (1 - f) ** (-lam)

def upper_bound(f):
    if G(f) <= 0:
        return np.nan
    hi = 0.5
    while phi(hi, f) <= 1:         # find lambda where phi > 1, then bracket
        hi *= 2
    lam_star = brentq(lambda lam: phi(lam, f) - 1, 1e-4, hi)
    return a ** lam_star

# ---------------- Monte Carlo ----------------
def simulate():
    rng = np.random.default_rng(SEED)
    names = list(FRACTIONS) + ["Fixed dollar"]
    t = {n: dict(ever=0, ended=0, sum_x=0.0, sum_x2=0.0) for n in names}
    log_a = np.log(a)

    for _ in range(M // CHUNK):
        win = rng.random((CHUNK, N)) < p          # True = win

        for name, f in FRACTIONS.items():
            # X_n = ln(W_n / W0)
            X = np.where(win, np.log(1 + f), np.log(1 - f)).cumsum(axis=1)
            t[name]["ever"] += np.count_nonzero(X.min(axis=1) <= log_a)
            t[name]["ended"] += np.count_nonzero(X[:, -1] <= log_a)
            t[name]["sum_x"] += X[:, -1].sum()
            t[name]["sum_x2"] += (X[:, -1] ** 2).sum()

        # fixed-dollar betting
        W = W0 + FIXED_BET * np.where(win, 1, -1).cumsum(axis=1)
        t["Fixed dollar"]["ever"] += np.count_nonzero(W.min(axis=1) <= a * W0)
        t["Fixed dollar"]["ended"] += np.count_nonzero(W[:, -1] <= a * W0)
    return t

def main():
    t = simulate()
    rows = []

    print(f"p={p}, a={a}, N={N}, W0=${W0}, paths={M:,}, seed={SEED}, f*={F_STAR:.2f}\n")

    # mean and spread of log growth
    print("TEST 1  Growth and volatility of X_N = ln(W_N/W0)")
    print(f"{'strategy':<14}{'f':>6}{'G(f)':>10}{'sim mean':>10}{'sigma(f)':>10}{'sim sd':>10}")
    sim = {}
    for name, f in FRACTIONS.items():
        mean_x = t[name]["sum_x"] / M
        sd_x = np.sqrt(t[name]["sum_x2"] / M - mean_x ** 2)
        sim[name] = (mean_x / N, sd_x / np.sqrt(N))          # per-round growth and sigma
        print(f"{name:<14}{f:>6.3f}{G(f):>10.5f}{sim[name][0]:>10.5f}"
              f"{sigma(f):>10.5f}{sim[name][1]:>10.5f}")

    # L_N <= R_N <= a^lambda*
    print("\nTEST 2  Bounds on the risk of ruin")
    print(f"{'strategy':<14}{'f':>6}{'L normal':>10}{'L sim':>9}{'R sim':>9}"
          f"{'+/-95%':>8}{'a^lam*':>9}   bracket")
    for name, f in FRACTIONS.items():
        R = t[name]["ever"] / M
        Ls = t[name]["ended"] / M
        se95 = 1.96 * np.sqrt(R * (1 - R) / M)
        U = upper_bound(f)
        ok = (Ls <= R) and (np.isnan(U) or R <= U + se95)
        u_txt = f"{U:9.4f}" if not np.isnan(U) else "      n/a"
        print(f"{name:<14}{f:>6.3f}{L_normal(f):>10.4f}{Ls:>9.4f}{R:>9.4f}"
              f"{se95:>8.4f}{u_txt}   {'holds' if ok else 'FAILS'}")
        rows.append(dict(strategy=name, f=f, G=G(f), sigma=sigma(f),
                         sim_growth=sim[name][0], sim_sigma=sim[name][1],
                         L_normal=L_normal(f), L_sim=Ls, R_sim=R, R_ci95=se95, upper=U))

    # near-Kelly (f* + delta)
    print("\nTEST 3  Change relative to Kelly, delta = f/f* - 1")
    print(f"{'strategy':<14}{'delta':>7}{'G ratio:':>10}{'1-d^2':>8}{'exact':>8}{'sim':>8}"
          f"{'  sigma ratio:':>15}{'1+d':>7}{'exact':>8}{'sim':>8}")
    g_star, s_star = sim["Full Kelly"]
    by_name = {r["strategy"]: r for r in rows}
    for name, f in FRACTIONS.items():
        d = f / F_STAR - 1
        by_name[name].update(
            delta=d,
            G_ratio_pred=1 - d ** 2, G_ratio_exact=G(f) / G(F_STAR), G_ratio_sim=sim[name][0] / g_star,
            sigma_ratio_pred=1 + d, sigma_ratio_exact=sigma(f) / sigma(F_STAR), sigma_ratio_sim=sim[name][1] / s_star)
        print(f"{name:<14}{d:>7.2f}{'':>10}{1 - d**2:>8.3f}{G(f)/G(F_STAR):>8.3f}"
              f"{sim[name][0]/g_star:>8.3f}{'':>15}{1 + d:>7.3f}"
              f"{sigma(f)/sigma(F_STAR):>8.3f}{sim[name][1]/s_star:>8.3f}")

    # fixed-dollar betting vs classical gambler's ruin
    d_units = (1 - a) * W0 / FIXED_BET                 # wagers to lose before reaching a*W0
    classical = (q / p) ** d_units                     # infinite-horizon ruin probability
    fd = t["Fixed dollar"]
    print(f"\nTEST 4  Fixed-dollar betting, B=${FIXED_BET}  (ruin after {d_units:.0f} net losses)")
    print(f"  simulated R_N          = {fd['ever'] / M:.4f}")
    print(f"  simulated L_N (ended)  = {fd['ended'] / M:.4f}")
    print(f"  classical (q/p)^{d_units:.0f} (infinite horizon) = {classical:.4f}")
    rows.append(dict(strategy=f"Fixed ${FIXED_BET}", f=np.nan, G=np.nan, sigma=np.nan,
                     sim_growth=np.nan, sim_sigma=np.nan, L_normal=np.nan,
                     L_sim=fd["ended"] / M, R_sim=fd["ever"] / M, R_ci95=np.nan,
                     upper=classical,
                     delta=np.nan, G_ratio_pred=np.nan, G_ratio_exact=np.nan, G_ratio_sim=np.nan,
                     sigma_ratio_pred=np.nan, sigma_ratio_exact=np.nan, sigma_ratio_sim=np.nan))

    with open("results.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved results.csv")

if __name__ == "__main__":
    main()