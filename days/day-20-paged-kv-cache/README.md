# Day 20: KV-cache memory, contiguous slots vs paged blocks

New-tech track, step 3 (the idea behind vLLM's PagedAttention, without a GPU). `kv_sim.py` computes how much KV
cache a server has to **reserve** for 1000 requests to Qwen2.5-0.5B under different allocators.

**This is a simulation on a seeded synthetic workload, not a measurement of a real server.** Each request is a
shared 512-token system prompt plus a lognormal user turn (median about 150 tokens, capped at 3000) and a lognormal
answer (capped at `max_tokens` 512). Model geometry: 24 layers, 2 KV heads (grouped-query attention), head_dim 64,
fp16, so one token costs 2 x 24 x 2 x 64 x 2 = **12288 bytes** of KV cache.

## Result (seed 0, 1000 requests, 891379 tokens actually used, 1 GiB KV budget)

| Allocator | Reserved tokens | Used / reserved | Requests that fit in 1 GiB |
|---|---|---|---|
| contiguous, slot = max_model_len 4096 | 4096000 | 0.218 | 21 |
| contiguous, slot = prompt + max_tokens | 1243604 | 0.717 | 70 |
| paged, block 8 | 894792 | 0.996 | 97 |
| paged, block 16 | 898576 | 0.992 | 97 |
| paged, block 32 | 906496 | 0.983 | 96 |
| paged, block 128 | 952960 | 0.935 | 91 |
| paged, block 16, shared system prompt stored once | 387088 | 2.303 | 225 |

Raw numbers: `results.json`.

## What I take from it

- Reserving a full context slot per request wastes almost 80% of the KV cache: 21 concurrent requests instead of 97.
- Reserving prompt + max_tokens is better (0.72) but still pays for answers that stop early; most of the gap to paged
  allocation is that unused answer budget.
- Paged allocation only wastes the unfilled part of each request's last block. Block 16 keeps 99.2%; even block 128
  keeps 93.5%. Smaller blocks win on memory, but real kernels pay per-block overhead, which this simulation ignores.
- The big jump is prefix sharing: storing the 512-token system prompt once (32 full blocks) more than doubles the
  requests that fit (97 to 225). "Used / reserved" goes above 1 because shared blocks serve many requests.

Limits: no eviction, preemption or time dimension (every request is resident at once), no allocator or kernel
overhead, and the workload shape is assumed, not taken from real traffic.

## Run

```
pytest -q            # 5 tests
python kv_sim.py     # writes results.json
```
