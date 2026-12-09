import numpy as np, sys
sys.path.insert(0, "/tmp/sim")
import plateau_sim as P
for depth in (0.03, 0.05):
    r = {"best trial": [], "centre": []}
    for rep in range(40):
        rng = np.random.default_rng(5500 + rep)
        c = rng.uniform(0.3, 0.7, P.REL)
        f = lambda x, c=c: (0.02 if np.linalg.norm(x[:P.REL] - c) < 0.3 else 0) - (depth if np.linalg.norm(x[:P.REL] - c) < 0.12 else 0)
        X, Y = P.search(f, rng, seed=rep)
        b = int(np.argmax(Y.mean(1))); mem = P.plateau_members(Y, b)
        near = [i for i in mem if np.linalg.norm(X[i] - X[b]) < 0.5]
        z = X[near].mean(0) if len(near) >= 3 else X[b]
        r["best trial"].append(0.02 - f(X[b])); r["centre"].append(0.02 - f(z))
    a = {k: np.array(v) for k, v in r.items()}; d = a["best trial"] - a["centre"]
    print(f"ring plateau with a hole {depth} deep in the middle: regret best trial {a['best trial'].mean():.4f}, centre {a['centre'].mean():.4f}, centre in the hole {np.mean(a['centre'] > 0.02 + 1e-9):.0%} (diff {d.mean():+.4f} ± {1.96*d.std(ddof=1)/np.sqrt(len(d)):.4f})")
