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
