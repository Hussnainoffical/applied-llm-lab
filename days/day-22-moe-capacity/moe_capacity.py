"""Day 22: Mixture-of-Experts token dropping vs capacity factor and router skew.

Expert capacity and the load-balancing loss follow Fedus, Zoph, Shazeer, "Switch Transformers" (JMLR 2022):
capacity = capacity_factor * tokens * k / experts, overflow tokens are dropped (passed through the residual);
aux loss = N * sum_i f_i * P_i. Router preferences here are synthetic (Zipf-like skew), so this is a
simulation, not a trained router.
"""
import json
import math
import random


def router_probs(tokens, experts, skew, rng):
    """Per-token softmax over experts: expert popularity follows rank^-skew, plus per-token noise."""
    base = [math.log((i + 1) ** -skew) for i in range(experts)]
    out = []
    for _ in range(tokens):
        logits = [b + rng.gauss(0, 1) for b in base]
        m = max(logits)
        e = [math.exp(x - m) for x in logits]
        s = sum(e)
        out.append([x / s for x in e])
    return out


def route(probs, k, capacity_factor):
    """Top-k routing in token order; returns drop rate, per-expert load and the Switch aux loss."""
    n_tok, n_exp = len(probs), len(probs[0])
    cap = math.floor(capacity_factor * n_tok * k / n_exp)
    load = [0] * n_exp
    dropped = 0
    for p in probs:
        for e in sorted(range(n_exp), key=lambda i: -p[i])[:k]:
            if load[e] < cap:
                load[e] += 1
            else:
                dropped += 1
    top1 = [max(range(n_exp), key=lambda i: p[i]) for p in probs]
    f = [top1.count(i) / n_tok for i in range(n_exp)]
    P = [sum(p[i] for p in probs) / n_tok for i in range(n_exp)]
    aux = n_exp * sum(fi * pi for fi, pi in zip(f, P))
    return {"capacity": cap, "drop_rate": dropped / (n_tok * k), "max_load": max(load), "aux_loss": aux}


def run(tokens=4096, experts=8, k=2, seed=0):
    rows = []
    for skew in (0.0, 0.5, 1.0):
        probs = router_probs(tokens, experts, skew, random.Random(seed))
        for cf in (1.0, 1.25, 1.5, 2.0):
            r = route(probs, k, cf)
            rows.append({"skew": skew, "capacity_factor": cf, "capacity": r["capacity"],
                         "drop_rate": round(r["drop_rate"], 4), "aux_loss": round(r["aux_loss"], 3)})
    return rows


if __name__ == "__main__":
    rows = run()
    for r in rows:
        print(r)
    with open("results.json", "w") as f:
        json.dump(rows, f, indent=1)
