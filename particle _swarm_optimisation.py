import math
import numpy as np
print("-----1BF24CS309(Suryansh_Singh)-----")

ASSETS = ["Tech stocks", "Healthcare", "Energy", "Bonds", "Gold"]
MU = np.array([0.14, 0.10, 0.09, 0.04, 0.06])   # sample expected returns
VOL = np.array([0.25, 0.18, 0.22, 0.05, 0.15])  # sample volatilities
CORR = np.array([[1.0, 0.5, 0.4, 0.0, 0.1],
                 [0.5, 1.0, 0.3, 0.1, 0.1],
                 [0.4, 0.3, 1.0, 0.0, 0.2],
                 [0.0, 0.1, 0.0, 1.0, 0.3],
                 [0.1, 0.1, 0.2, 0.3, 1.0]])
COV = np.outer(VOL, VOL) * CORR

def pso_portfolio(N=40, max_iter=200, w_start=0.9, w_end=0.4, c1=2.0, c2=2.0,
                  lower=0.0, upper=1.0, m_runs=10, risk_free=0.02, max_weight=0.40):
    D = len(ASSETS)
    v_max = 0.2 * (upper - lower)

    def normalize(raw):
        s = raw.sum()
        return raw / s if s > 0 else np.full(D, 1.0 / D)

    def fitness(raw):
        w = normalize(raw)
        net = float(w @ MU)
        risk = math.sqrt(float(w @ COV @ w))
        violation = np.maximum(0.0, w - max_weight).sum()
        if violation > 0:
            return -10 * violation
        return (net - risk_free) / risk  # Sharpe ratio

    def run_pso():
        x = np.random.uniform(lower, upper, (N, D))
        v = np.random.uniform(-v_max, v_max, (N, D))
        pbest_x = x.copy()
        pbest_fit = np.array([fitness(p) for p in x])
        g = pbest_fit.argmax()
        gbest_x, gbest_fit = pbest_x[g].copy(), pbest_fit[g]

        for t in range(max_iter):
            w = w_start - (w_start - w_end) * t / max_iter
            for i in range(N):
                r1, r2 = np.random.rand(D), np.random.rand(D)
                v[i] = (w * v[i] + c1 * r1 * (pbest_x[i] - x[i])
                        + c2 * r2 * (gbest_x - x[i]))
                v[i] = np.clip(v[i], -v_max, v_max)
                x[i] = np.clip(x[i] + v[i], lower, upper)
                fit = fitness(x[i])
                if fit > pbest_fit[i]:
                    pbest_fit[i], pbest_x[i] = fit, x[i].copy()
                    if fit > gbest_fit:
                        gbest_fit, gbest_x = fit, x[i].copy()
        return gbest_x, gbest_fit

    results = [run_pso() for _ in range(m_runs)]
    best_x, best_fit = max(results, key=lambda r: r[1])
    weights = normalize(best_x)

    print("Optimal portfolio")
    for name, wt in zip(ASSETS, weights):
        print(f"  {name:<12}: {wt * 100:.1f}%")
    print(f"Expected return : {weights @ MU * 100:.2f}%")
    print(f"Volatility      : {math.sqrt(weights @ COV @ weights) * 100:.2f}%")
    print(f"Sharpe ratio    : {best_fit:.4f}")
    eq = np.full(D, 1.0 / D)
    print(f"(Equal weight Sharpe for comparison: {fitness(eq):.4f})")
    print(f"Best over {m_runs} runs: {best_fit:.4f}, worst: {min(r[1] for r in results):.4f}")
    return weights, best_fit

if __name__ == "__main__":
    pso_portfolio()