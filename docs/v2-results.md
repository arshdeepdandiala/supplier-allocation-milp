# v2 results: risk-aware sourcing

Each milestone adds a section. All policies are scored on the same 10,000 out-of-sample scenarios
(`evaluate.EVAL_SEED`), never on scenarios they were optimised on. One quarter: 30 items, about
145,000 units and $275K of purchases at list price.

## M2: deterministic model at scale and the baselines

`python -m supplier_allocation.evaluate` → `results/v2_baselines.csv`

| Policy | What the plan says | Expected cost | Expected profit | Profit in the worst 5% of quarters | Fill rate | Suppliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Careful buyer (50% cap) | | $291.9K | $99.9K | $59.4K | 92.3% | 7 |
| EV MILP | $257.1K | $286.2K | $105.6K | $65.7K | 92.1% | 6 |
| EV MILP + 50% cap | $261.7K | $289.7K | $102.1K | $62.7K | 92.3% | 6 |

**Findings**

1. **The plan is 11% too optimistic.** The EV MILP expects to pay $257.1K. Against real demand uncertainty and
   supplier failures it pays $286.2K on average, because spot buys and lost sales only ever add cost. This gap is
   what the two-stage model in M3 has to close.
2. **The MILP still beats the rule-follower out of sample**: $5.7K (2.0%) lower cost and $5.7K more profit per
   quarter, at the same fill rate.
3. **"Always dual-source" does not buy protection here.** A 50% cap costs $3.5K a quarter on average, and the worst
   5% of quarters get *worse* ($62.7K profit vs $65.7K). The tail is driven by demand, not by disruptions: with
   demand fixed at its mean, the worst-5% cost falls from $483K to $299K, while removing every disruption only takes
   it to $472K. A share cap spreads supplier risk, which is the smaller risk. M4 tests whether CVaR finds a better
   hedge.
4. **Lead-time cost is small.** The safety-stock cost $g_{ij}$ is 0.1–0.9% of the unit price (median 0.45%), about
   $1.4K a quarter. It breaks near-ties between suppliers but does not drive the allocation. It stays in the model
   because it is real and cheap to include.
5. **The v1 model scales.** Building it with index maps instead of key scans and solving the 157-offer, 471-tier
   instance takes about 1 second in HiGHS.

## Fixes made in M2

- **Risk is measured on profit, not cost.** A high-demand quarter costs more because more is bought and sold. CVaR
  on cost would treat the best quarters as the riskiest. Lost sales are charged at the shelf price, so
  profit = demand revenue − cost, and CVaR is taken on −profit. The expected value is unchanged, and the plan's
  model (M3/M4) uses $Q_\omega - \sum_j p_j d_{j\omega}$ inside the CVaR constraint.
- **The outage filter in M1 missed FOODS_3_090.** Stray sales of 1 to 4 units hid its 30-day DC outage from a
  "7 zero days in a row" rule. The rule is now "a week selling under 10% of normal". Five of the 30 items were swapped. Hold-out
  coverage of the 50/80/90% intervals went from 48/77/84% to 54/80/90%.
