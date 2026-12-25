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

## M3: two-stage stochastic model

`python -m supplier_allocation.saa` (about 16 minutes) → `results/v2_saa_stability.csv`, `v2_two_stage.csv`,
`v2_vss_evpi.csv`

**How many scenarios?** Five independent samples were solved at each size, and every solution was scored on the same
10,000 out-of-sample quarters.

| Scenarios N | In-sample objective (mean ± sd) | Out-of-sample cost (mean ± sd) | Solve time |
| ---: | ---: | ---: | ---: |
| 50 | $284.7K ± 5.1K | $284.21K ± 0.09K | 7 s |
| 100 | $285.6K ± 5.8K | $284.00K ± 0.13K | 12 s |
| 200 | $282.3K ± 4.2K | $283.93K ± 0.08K | 36 s |
| 400 | $281.7K ± 1.5K | $283.90K ± 0.14K | 95 s |

The out-of-sample cost stops improving at N = 200, and the five solutions there are within $0.1K of each other, so
N = 200 is used from here on. The in-sample objective is the noisy number. Its spread is $4K, so one sample can make
the model look $5K better or worse than it is. Every result below is out of sample for that reason.

**The two-stage policy vs the baselines** (N = 200, 10,000 out-of-sample quarters):

| Policy | Expected cost | Expected profit | Profit in the worst 5% | Fill rate | Suppliers | Units contracted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Careful buyer (50% cap) | $291.9K | $99.9K | $59.4K | 92.4% | 7 | 146.9K |
| EV MILP | $286.2K | $105.6K | $65.7K | 92.1% | 6 | 145.4K |
| EV MILP + 50% cap | $289.7K | $102.1K | $62.7K | 92.3% | 6 | 145.5K |
| **Two-stage SAA** | **$283.9K** | **$107.9K** | $64.5K | **92.7%** | 4 | 157.4K |

| Measure | Value | Meaning |
| --- | ---: | --- |
| VSS | $2.3K per quarter (0.8%) | What modelling the uncertainty is worth over planning on the mean |
| EVPI | $16.1K per quarter (5.8%) | What knowing demand and deliveries in advance would be worth |

**Findings**

1. **The stochastic model wins, but modestly.** It is $2.3K a quarter (0.8%) cheaper than the EV plan and $7.9K
   (2.7%) cheaper than the careful buyer, with a higher fill rate. A small VSS is the honest result here: with spot
   supply and leftovers that keep 90% of their value, a mean-based plan is not far off.
2. **It hedges by buying more, not by spreading.** It contracts 8% more units than the EV plan (157K vs 145K) from
   4 suppliers instead of 6. It relies on cheap volume and the salvage value of leftovers ($40.9K of credit vs
   $28.7K) to cut spot buys and lost sales. That makes the salvage assumption important: M5 tests it.
3. **The risk-neutral model gives up a little tail.** Its worst 5% of quarters earn $64.5K against the EV plan's
   $65.7K. Trading some expected profit back for the tail is M4's job.
4. **Information is worth 7 times more than optimisation here.** EVPI ($16.1K) is seven times VSS ($2.3K). A
   better quarterly forecast, or a contract that can be adjusted mid-quarter, is worth far more than a smarter
   solver. This links back to the forecasting engine.

## M4: CVaR vs a share cap

`python -m supplier_allocation.frontier` (about 23 minutes) → `results/v2_frontier.csv`,
`docs/figures/v2_frontier.png`

Both protections are applied to the two-stage model on the same 200-scenario sample. The CVaR sweep puts weight λ on
CVaR95 of the loss. The share-cap sweep keeps the risk-neutral objective and caps any supplier at α of an item. Every
solution is scored on the same 10,000 out-of-sample quarters.

![CVaR vs share cap frontier](figures/v2_frontier.png)

| Policy | Expected profit | Worst-5% profit | Fill rate | Units contracted |
| --- | ---: | ---: | ---: | ---: |
| Risk-neutral (λ = 0) | $107.9K | $64.5K | 92.7% | 157.4K |
| CVaR λ = 0.1 | $107.8K | $65.4K | 92.4% | 153.8K |
| CVaR λ = 0.25 | $107.5K | $65.6K | 92.2% | 151.3K |
| CVaR λ = 0.5 | $106.1K | **$67.0K** | 90.6% | 136.4K |
| CVaR λ = 0.9 | $100.5K | $66.4K | 89.0% | 125.2K |
| Cap 80% | $107.7K | $63.6K | 93.5% | 164.2K |
| Cap 60% | $107.5K | $62.8K | 93.6% | 165.7K |
| Cap 50% | $105.4K | $61.1K | 93.6% | 164.8K |
| Cap 40% | $100.3K | $55.7K | 93.9% | 165.9K |

**Findings**

1. **At equal expected profit, CVaR protects the bad quarters and a share cap does not.** CVaR λ = 0.25 and a 60% cap
   both give up about $0.4K of expected profit. CVaR raises worst-5% profit by $1.1K, while the cap lowers it by
   $1.7K. Every cap from 80% to 40% makes the worst quarters worse.
2. **The bad quarters are low-demand quarters, not supplier failures.** CVaR protects them by contracting less
   (157K → 136K units at λ = 0.5), so less stock is left over when demand falls short. A share cap does the opposite:
   it spreads more volume over more suppliers. That guards against the smaller risk and raises the overstock.
3. **Protection has a service cost.** CVaR λ = 0.5 lifts worst-5% profit by $2.5K but cuts the fill rate from 92.7%
   to 90.6%. Caps raise fill to 93.6–93.9%. The right λ depends on what a stock-out costs beyond lost revenue
   (goodwill, penalties), which this model does not price.
4. **Above λ = 0.5 the frontier turns back.** With 200 scenarios the 5% tail is only 10 scenarios, so a heavy CVaR
   weight overfits them: out of sample, both profits fall. λ between 0.1 and 0.5 is the useful range.
5. **Recommendation:** use λ = 0.1 to 0.25 as the default. It gains $0.8–1.1K of worst-quarter profit for $0.1–0.4K
   of expected profit, and fill drops by under a point. Use a cap only where a contract or regulation demands it, and
   price it with this chart.

## M5: sensitivity and scorecard

`python -m supplier_allocation.sensitivity` (about 12 minutes) → `results/v2_sensitivity.csv`,
`results/v2_lead_time_check.csv`

For each scenario, the instance is changed, then the EV MILP, the two-stage model and CVaR λ = 0.25 are re-solved.
All three are scored on 10,000 fresh quarters drawn under the same change.

| Scenario | EV profit | Two-stage profit | VSS | Fill, EV → two-stage | Worst-5%, two-stage → CVaR | CVaR's cost in expected profit |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Base | $105.6K | $107.9K | +$2.3K | 92.1% → 92.7% | $64.5K → $65.6K (+1.1K) | −0.4K |
| Leftovers worth 60% | $95.2K | $97.6K | +$2.4K | 92.1% → 89.4% | $54.7K → $57.8K (+3.1K) | −1.3K |
| Demand spread × 1.5 | $101.2K | $105.3K | +$4.0K | 77.6% → 79.9% | $48.6K → $52.5K (+3.8K) | −1.3K |
| Disruption odds × 2 | $101.0K | $103.8K | +$2.9K | 90.3% → 91.9% | $61.1K → $62.0K (+0.9K) | −0.4K |
| Common-cause risk only | $105.7K | $107.9K | +$2.2K | 92.2% → 92.2% | $64.9K → $66.2K (+1.4K) | −0.2K |
| Spot premium 50% | $96.0K | $100.9K | +$4.9K | 92.1% → 93.6% | $57.2K → $57.5K (+0.4K) | −0.8K |
| Spot capacity halved | $102.6K | $105.2K | +$2.6K | 87.2% → 89.2% | $60.4K → $63.5K (+3.1K) | −0.1K |

**Findings**

1. **The two-stage model beats the EV plan in all 7 scenarios**, by $2.2K to $4.9K a quarter. The gain grows when
   mistakes cost more: with a 50% spot premium it doubles.
2. **The M3 gain does not rest on the salvage assumption.** When leftovers keep only 60% of their value, the
   two-stage model still wins by $2.4K. It simply buys less and accepts a lower fill rate (89.4%) instead of
   overstock.
3. **CVaR λ = 0.25 lifts worst-quarter profit in every scenario**, by $0.4K to $3.8K, for $0.1K to $1.3K of expected
   profit. It helps most where overstock or a demand miss hurts most (cheap leftovers, wider demand, scarce spot
   supply).
4. **Common-cause risk changes little.** Moving all supplier risk into regional shocks moves profit by under $0.3K.
   Demand risk dominates, as M2 found.
5. **The lead-time cost approximation holds.** The simulated blend needs about 4% more safety stock than the linear
   $g_{ij}$: $1,431 against $1,369 a quarter. Blending is not cheaper, as one might guess, because mixing a 6-day and
   a 13-day supplier adds the spread between them. The $62 gap is too small to change any decision.

### Scorecard against the plan's targets

| Target (`docs/v2-plan.md` §4) | Result | Verdict |
| --- | --- | --- |
| Stochastic beats EV out of sample (VSS > 0) | $2.3K a quarter in the base case, $2.2–4.9K in all 7 scenarios; reason: it covers demand risk with extra cheap volume or, when leftovers are cheap, by buying less | **Met** |
| CVaR beats a 50% share cap on the worst quarters at equal expected cost | At −$0.4K of expected profit, CVaR adds $1.1K of worst-5% profit and a 60% cap loses $1.7K. Every cap makes the tail worse | **Met** |
| Every result in $ per quarter and fill rate | All tables report both | **Met** |

## M7: Benders decomposition by scenario

`python -m supplier_allocation.benders_study` (about an hour) → `results/benders_scaling.csv`,
`docs/figures/benders_scaling.png`; `--tail` → `results/benders_tail.csv`. Design and reasoning:
[v2-benders.md](v2-benders.md).

![Benders vs extensive form solve time](figures/benders_scaling.png)

| Scenarios N | Risk-neutral: extensive form | Risk-neutral: Benders | CVaR λ = 0.25: extensive form | CVaR λ = 0.25: Benders |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 17 s | 11 s | 37 s | 81 s |
| 200 | 34 s | 8 s | 40 s | 70 s |
| 400 | 65 s | 6 s | 106 s | 105 s |
| 800 | 182 s | 21 s | 476 s | 229 s |
| 1,600 | 419 s | **10 s** | 1,167 s | 900 s (limit, 0.10% gap) |
| 3,200 | | 10 s | | 900 s (limit, 0.33% gap) |
| 6,400 | | 12 s | | |

**Findings**

1. **Risk-neutral, Benders is 42× faster at 1,600 scenarios** and its time does not grow with N (6–21 s up to 6,400).
   Both methods reach the same objective within the 0.1% gap; Benders' lower bound certifies it.
2. **With CVaR, Benders loses below 400 scenarios and is 2× faster at 800.** CVaR couples items within a scenario, so
   its cuts are dense and one per scenario, and the master grows with N. Reported as found.
3. **Cutting per item, not per scenario, was the key design choice.** The classic single-cut version was still 0.4%
   from optimal after 600 s on 50 scenarios; cuts per item solve it in 13 s.
4. **Larger samples remove M4's overfitting.** At N = 800, λ = 0.9 lifts worst-5% profit to $68.3K (vs $66.4K at
   N = 200, where the frontier turned back), and λ = 0.5 earns $0.5K more expected profit for the same tail.

