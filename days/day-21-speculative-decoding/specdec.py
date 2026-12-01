"""Day 21: how much speculative decoding can buy, closed form vs Monte Carlo.

Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding" (ICML 2023):
with per-token acceptance rate alpha (assumed i.i.d.) and gamma draft tokens per step, one target
forward pass yields E = (1 - alpha^(gamma+1)) / (1 - alpha) tokens, and the walltime improvement is
E / (gamma * c + 1), where c = draft forward cost / target forward cost.
Simulation, not a measurement on real models.
"""
import json
import random


def expected_tokens(alpha, gamma):
    if alpha == 1:
        return gamma + 1
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def speedup(alpha, gamma, c):
    return expected_tokens(alpha, gamma) / (gamma * c + 1)


def simulate(alpha, gamma, steps=200_000, seed=0):
    """Tokens per target pass: accepted drafts until the first rejection, plus one token from the target."""
    rng = random.Random(seed)
    total = 0
    for _ in range(steps):
        accepted = 0
        while accepted < gamma and rng.random() < alpha:
            accepted += 1
        total += accepted + 1  # the target always contributes one (corrected or bonus) token
    return total / steps


def best_gamma(alpha, c, max_gamma=16):
    return max(range(1, max_gamma + 1), key=lambda g: speedup(alpha, g, c))


def run():
    rows = []
    for alpha in (0.5, 0.6, 0.7, 0.8, 0.9):
        for c in (0.05, 0.2, 0.5):
            g = best_gamma(alpha, c)
            rows.append({
                "alpha": alpha, "c": c, "best_gamma": g,
                "tokens_per_pass": round(expected_tokens(alpha, g), 3),
                "simulated_tokens_per_pass": round(simulate(alpha, g), 3),
                "speedup": round(speedup(alpha, g, c), 2),
                "speedup_gamma_8": round(speedup(alpha, 8, c), 2),
            })
    return rows


if __name__ == "__main__":
    rows = run()
    for r in rows:
        print(r)
    with open("results.json", "w") as f:
        json.dump(rows, f, indent=1)
