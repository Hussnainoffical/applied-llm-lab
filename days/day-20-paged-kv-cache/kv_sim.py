"""Day 20: KV-cache memory for Qwen2.5-0.5B, contiguous reservation vs paged blocks.

Simulation (seeded synthetic workload), not a measurement of a real server.
Model geometry: 24 layers, 2 KV heads, head_dim 64 (Qwen2.5-0.5B, grouped-query attention).
"""
import json
import math
import random

LAYERS, KV_HEADS, HEAD_DIM, BYTES = 24, 2, 64, 2  # fp16 K and V
KV_BYTES_PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * BYTES  # K + V = 12288 bytes


def workload(n=1000, seed=0, system_prompt=512):
    """Requests as (prompt_len, output_len). Lognormal user turns on top of a shared system prompt."""
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        user = min(int(rng.lognormvariate(5.0, 0.9)), 3000)   # median ~150 tokens
        out = min(int(rng.lognormvariate(4.8, 0.8)) + 1, 512)  # capped by max_tokens=512
        reqs.append((system_prompt + user, out))
    return reqs


def contiguous(reqs, reserve):
    """Tokens reserved per request by a contiguous allocator; reserve(prompt) -> slot length."""
    return sum(reserve(p) for p, _ in reqs)


def paged(reqs, block, shared_prefix=0):
    """Blocks of `block` tokens allocated on demand; full blocks of a shared prefix stored once."""
    shared_blocks = shared_prefix // block
    total = shared_blocks * block if shared_prefix else 0
    for p, o in reqs:
        own = p + o - shared_blocks * block
        total += math.ceil(own / block) * block
    return total


def run(max_model_len=4096, max_tokens=512, system_prompt=512, budget_gib=1.0):
    reqs = workload(system_prompt=system_prompt)
    used = sum(p + o for p, o in reqs)
    rows = {
        "contiguous max_model_len": contiguous(reqs, lambda p: max_model_len),
        "contiguous prompt+max_tokens": contiguous(reqs, lambda p: p + max_tokens),
    }
    for b in (8, 16, 32, 128):
        rows[f"paged block {b}"] = paged(reqs, b)
    rows["paged block 16 + shared system prompt"] = paged(reqs, 16, shared_prefix=system_prompt)
    budget_tokens = budget_gib * 2**30 / KV_BYTES_PER_TOKEN
    out = {"kv_bytes_per_token": KV_BYTES_PER_TOKEN, "requests": len(reqs), "tokens_used": used, "rows": {}}
    for name, reserved in rows.items():
        per_req = reserved / len(reqs)
        out["rows"][name] = {
            "reserved_tokens": reserved,
            "logical_per_physical": round(used / reserved, 3),
            "concurrent_requests_in_budget": int(budget_tokens // per_req),
        }
    return out


if __name__ == "__main__":
    res = run()
    print(json.dumps(res, indent=1))
    with open("results.json", "w") as f:
        json.dump(res, f, indent=1)
