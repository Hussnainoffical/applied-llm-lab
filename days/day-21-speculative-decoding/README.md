# Day 21: what speculative decoding can buy, closed form vs Monte Carlo

New-tech track, step 4. A small draft model proposes `gamma` tokens, the big target model checks them all in one
forward pass, keeps the accepted prefix and adds one token of its own. `specdec.py` computes the gain from the
formulas in Leviathan, Kalman and Matias, *Fast Inference from Transformers via Speculative Decoding*
(ICML 2023, arXiv:2211.17192), and checks the token count with a seeded Monte Carlo run (200000 steps per row).

- Tokens per target pass: E = (1 - alpha^(gamma+1)) / (1 - alpha), alpha = chance a draft token is accepted.
- Walltime improvement: E / (gamma * c + 1), c = cost of one draft pass / cost of one target pass.

**This is a model of the method under the paper's assumptions (i.i.d. acceptance, a target pass over gamma+1
tokens costs the same as over 1), not a measurement on real models.**

## Result (best gamma searched from 1 to 16)

| alpha | c | best gamma | tokens per target pass (Monte Carlo) | speedup at best gamma | speedup at gamma 8 |
|---|---|---|---|---|---|
| 0.5 | 0.05 | 3 | 1.875 (1.877) | 1.63x | 1.43x |
| 0.5 | 0.2 | 1 | 1.500 (1.501) | 1.25x | 0.77x |
| 0.5 | 0.5 | 1 | 1.500 (1.501) | 1.00x | 0.40x |
| 0.7 | 0.05 | 6 | 3.059 (3.057) | 2.35x | 2.28x |
| 0.7 | 0.2 | 3 | 2.533 (2.532) | 1.58x | 1.23x |
| 0.7 | 0.5 | 1 | 1.700 (1.699) | 1.13x | 0.64x |
| 0.8 | 0.05 | 8 | 4.329 (4.324) | 3.09x | 3.09x |
| 0.8 | 0.2 | 4 | 3.362 (3.358) | 1.87x | 1.66x |
| 0.9 | 0.05 | 13 | 7.712 (7.724) | 4.67x | 4.38x |
| 0.9 | 0.2 | 7 | 5.695 (5.695) | 2.37x | 2.36x |
| 0.9 | 0.5 | 3 | 3.439 (3.440) | 1.38x | 1.23x |

All 15 rows (alpha 0.5 to 0.9 in steps of 0.1): `results.json`. Monte Carlo and closed form agree within 0.2%.

## What I take from it

- Acceptance rate is the lever. With a cheap draft (c 0.05), going from alpha 0.5 to 0.9 moves the best case from
  1.63x to 4.67x.
- A fixed gamma is a trap. gamma 8 with a draft that costs 20% of the target and alpha 0.5 is **slower** than plain
  decoding (0.77x); the same draft at gamma 1 still gives 1.25x.
- A draft that costs half the target barely pays off: at best 1.38x even with alpha 0.9, and break-even at alpha 0.5.
- The cheaper the draft, the longer the best gamma (alpha 0.8: gamma 8 at c 0.05, gamma 2 at c 0.5). Tune gamma per
  draft model and per workload, ideally from measured acceptance.

Limits: real acceptance is not i.i.d. (it drops on hard spans), a target pass over gamma+1 tokens is not free on
memory-bound hardware at large batch sizes, and sampling-based acceptance is not modelled separately.

## Run

```
pytest -q            # 5 tests
python specdec.py    # writes results.json
```
