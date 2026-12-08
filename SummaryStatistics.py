from math import log, sqrt, erf
from statistics import NormalDist

# Constants
p, q, a, N = 0.55, 0.45, 0.5, 100
L = abs(log(a))

def G(f): 
    return p * log(1 + f) + q * log(1 - f)
def s2(f): 
    return p * q * (log((1 + f)/(1 - f)))**2

f_opt = p-q

print("G*", G(f_opt), "sigma*", sqrt(s2(f_opt)), "G''(f*)=", -1/(4*p) - 1/(4*q), "-1/(4pq)=", -1/(4*p*q))
for f in (0.025, 0.05, 0.10, 0.15, 0.20):
    g = G(f)
    s = sqrt(s2(f))
    z = (-L - N*g)/(s * sqrt(N))
    print(f"f={f} G={g:.5f} sigma={s:.4f} mean X_N={N*g:.3f} sd X_N={s*sqrt(N):.3f} P(X_N<=-L)={NormalDist().cdf(z):.4f}")

# quadratic approx of G near f*
for h in (-0.05, -0.025, 0.025, 0.05):
    f = f_opt + h
    print(f"h={h:+.3f} G exact={G(f):.5f} approx={G(f_opt)-h*h/(8*p*q):.5f}  sigma exact={sqrt(s2(f)):.4f} sigma/sigma*={sqrt(s2(f))/sqrt(s2(f_opt)):.3f} G/G*={G(f)/G(f_opt):.3f}")