# Data

All data in this project is synthetic and produced by `src/supplier_allocation/data.py`.
No employer or customer data is used. The base instance in `data/raw/` was made with:

```bash
python -m supplier_allocation.data --suppliers 6 --products 4 --seed 42 --out data/raw
```

## Files

| File | One row per | Columns |
| --- | --- | --- |
| `suppliers.csv` | supplier | `fixed_cost` ($ per cycle if used), `defect_rate` (fraction) |
| `products.csv` | product | `demand` (units), `holding_cost` ($/unit over demand), `max_defect_rate` |
| `offers.csv` | supplier, product, price tier | `min_qty`, `max_qty`, `unit_price` ($/unit, all-units), `capacity` (units) |

## Generator assumptions

| Item | How it is drawn | Why |
| --- | --- | --- |
| Base price per product | uniform $20 to $100 | Typical range for industrial MRO and components |
| Supplier price factor | uniform 0.90 to 1.15 of base price | Spread between a discounter and a premium supplier |
| Defect rate | 4.5% minus 12% of (price factor - 0.90), plus noise, clipped to 0.5% to 5% | Cheaper suppliers tend to have worse quality, so price and quality trade off |
| Fixed cost per supplier | uniform $500 to $2,000 | Ordering, freight minimums and admin for one cycle |
| Demand | uniform 800 to 3,000 units | One purchasing cycle |
| Who offers what | each supplier offers each product with probability 0.8, at least 3 suppliers per product | Keeps a 60% share cap feasible |
| Capacity | 40% to 90% of demand | No single supplier can cover a product alone |
| Price tiers | MOQ at 3% to 8% of demand; breaks at 20% to 35% and 40% to 70% of demand; 4% to 8% and 8% to 15% off list | All-units discounts with realistic break points; tiers above capacity are dropped |
| Holding cost | 5% of base price per unit bought over demand | Cost of carrying extra stock into the next cycle |
| Max average defect rate | 3% for every product | One quality target, so trade-offs stay easy to read |

Extra units bought over demand are charged their full purchase price plus holding cost, with
no credit for using them next cycle. This is conservative: the model over-buys only when the
discount alone pays for it.

## v2 data (risk-aware sourcing)

`data/v2/` holds the v2 instance. **Items and demand are real** (Walmart M5, via the forecasting engine). **Suppliers are
synthetic.** Rebuild it with:

```bash
pip install -e ".[dev,engine]"
python -m inventory_optimization.data               # M5 download, once (~50 MB)
python -m supplier_allocation.demand                # items.csv, demand_model.csv, results/demand_coverage.csv
python -m supplier_allocation.suppliers             # suppliers.csv, regions.csv, offers.csv, item_costs.csv
```

### Items and quarterly demand (`demand.py`)

| Item | How | Why |
| --- | --- | --- |
| Items | Top 30 FOODS_3 items by CA revenue in the year before the hold-out, among steady sellers | Quarterly contracts are for staples |
| Steady seller | A sale at the CA DC in every 28-day window of the two history years, and no DC-wide outage (a week selling under 10% of normal) in the 8 weeks before the quarter | After an outage the engine's level reads the outage: FOODS_3_090 had a 30-day DC outage (with stray sales of 1 to 4 units) and its level fell from ~16,000 to 2,600 units a quarter |
| Level | Engine 10-day mean at the quarter's first origin (2015-05-25), × 91/10 | The engine is the demand source for every project in the portfolio |
| Spread | Log error of a quarter-ahead level forecast (trailing 28-day mean × 91), weekly over the two history years; per-item sd shrunk 50% toward the median | The engine's 10-day spread scaled to 91 days covered only 33% of hold-out quarters at the 90% level |
| Bias μ | Mean history log error, 0.104 | Learnt from history only |
| Correlation ρ | Mean pairwise correlation of the history log errors, 0.16, one common factor | Items move together a little (season, store traffic) |

**Hold-out check** (`results/demand_coverage.csv`; 3 quarters × 30 items, nothing from the hold-out used to fit): the
central 50/80/90% intervals hold 54/80/90% of actual quarters, with the quarter from 2015-08-24 the weakest (77% at
90%). M5 sensitivity still widens the spread by 1.5× to test whether it matters.

### Suppliers (`suppliers.py`, seed 7)

| Item | How it is drawn | Why |
| --- | --- | --- |
| Suppliers, regions | 8 suppliers in 3 regions, at least 2 per region | A regional shock must be able to hit two suppliers at once |
| Price factor | uniform 0.92 to 1.10 of unit cost (70% of the M5 shelf price) | Spread between a discounter and a premium supplier |
| Cheapness | (1.10 − factor) / 0.18, from 0 (dear) to 1 (cheap) | Drives every risk trait below, so cheap means risky |
| Defect rate | 1% + 3% × cheapness + noise, clipped to 0.5–5%; target 3% per item | Same trade-off as v1 |
| Lead time | mean 4 + 10 × cheapness + U(0, 2) days; sd = mean × (0.1 + 0.3 × cheapness) | Cheap suppliers are farther away and less reliable |
| Own failure | 2% + 6% × cheapness + U(0, 1%) per quarter | Plant outage, quality hold, insolvency |
| Regional shock | uniform 3% to 8% per region per quarter | Storm, port strike, wildfire |
| Delivered share when disrupted | uniform 0 to 60%, drawn per supplier | Partial delivery is more common than none |
| Fixed cost | uniform $500 to $2,000 per supplier per quarter | Contract management, freight minimums |
| Offers | each supplier offers each item with probability 0.6, at least 3 per item | 157 offers on the base instance |
| Capacity, tiers | as v1, relative to mean quarterly demand; discounts 3–6% and 6–10% | Grocery discounts are thinner than MRO |
| Spot price | 1.25 × the item's best list price, capped at 50% of mean demand | Backup supply costs more and is limited |
| Lost sale | the shelf price (revenue lost; the purchase cost is already in the objective, so the net loss is the margin) | |
| Lead-time cost $g_{ij}$ | $h_j \cdot SS_{ij} / \bar d_j$ with $SS_{ij} = 1.645\sqrt{(7 + L_i)\sigma_d^2 + \mu_d^2 \sigma_{L_i}^2}$; daily $\sigma_d$ from the engine's 10-day std (`std10`) | Weekly call-offs at 95% cycle service (IOMS ch. 6), cross-checked against `inventory_optimization` in the tests |
| Leftover | worth 90% of the cheapest contract price at quarter end, minus a quarter of holding (25%/yr) | It sells next quarter, less shrink |

On the base instance a supplier is disrupted in 7–14% of quarters, and in 45% of quarters at least one of the 8 is.
