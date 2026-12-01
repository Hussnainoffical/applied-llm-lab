# Day 22: Mixture-of-Experts token dropping vs capacity factor and router skew

New-tech track, step 5. In a Mixture-of-Experts layer each token goes to its top-k experts, but every expert has a
fixed **capacity** per batch: capacity = capacity_factor x tokens x k / experts. Assignments beyond that are dropped
(the token skips that expert through the residual). `moe_capacity.py` measures how many assignments get dropped and
computes the load-balancing loss from Fedus, Zoph and Shazeer, *Switch Transformers* (JMLR 2022, arXiv:2101.03961):
aux = N x sum_i f_i x P_i (f_i = share of tokens whose top-1 is expert i, P_i = mean router probability; 1.0 is
perfectly balanced).

**Simulation, not a trained router.** 4096 tokens, 8 experts, top-2, routing in token order. Router logits are an
expert-popularity term (rank^-skew) plus Gaussian noise per token; skew 0 means no preferred expert.

## Result (seed 0)

| Router skew | aux loss | Dropped at cf 1.0 | cf 1.25 | cf 1.5 | cf 2.0 |
|---|---|---|---|---|---|
| 0.0 (balanced) | 1.000 | 0.6% | 0.0% | 0.0% | 0.0% |
| 0.5 | 1.188 | 18.2% | 10.5% | 5.8% | 0.0% |
| 1.0 | 1.840 | 34.4% | 26.4% | 20.2% | 10.9% |

Raw rows: `results.json`.

## What I take from it

- With a balanced router, a capacity factor of 1.25 already drops nothing; even 1.0 loses only 0.6% from noise.
- A moderately skewed router (aux loss 1.19, only 19% above balanced) drops 18% of assignments at cf 1.0. A small
  rise in the aux loss is already a large quality signal.
- More capacity is a costly fix: at skew 1.0, doubling the capacity factor still drops 10.9% of assignments, and
  every expert buffer (memory and padded compute) doubles too. That is why training keeps the aux loss in the
  objective instead of only raising capacity.
- Drops land on the tokens routed last in the batch, so with token-order routing the end of a sequence suffers first.

Limits: synthetic router preferences, a fixed batch, no expert-choice or dropless routing (like MegaBlocks) and no
quality measurement, only drop counts.

## Run

```
pytest -q                 # 4 tests
python moe_capacity.py    # writes results.json
```
