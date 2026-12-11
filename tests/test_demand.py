import numpy as np
import pandas as pd
import pytest

from supplier_allocation import demand as dm


@pytest.fixture
def model() -> dm.DemandModel:
    return dm.DemandModel(
        items=["A", "B"],
        level=np.array([1000.0, 200.0]),
        sigma=np.array([0.3, 0.5]),
        mu=0.1,
        rho=0.4,
    )


def test_sample_matches_lognormal_moments(model):
    x = model.sample(np.random.default_rng(0), 200_000)
    assert x.shape == (200_000, 2)
    np.testing.assert_allclose(x.mean(axis=0), model.mean, rtol=0.01)
    np.testing.assert_allclose(np.median(x, axis=0), model.median, rtol=0.01)
    np.testing.assert_allclose(np.quantile(x, 0.95, axis=0), model.quantile(0.95), rtol=0.01)
    # log demand of the two items is correlated through the common factor only
    assert np.corrcoef(np.log(x).T)[0, 1] == pytest.approx(0.4, abs=0.01)


def test_mean_includes_lognormal_correction(model):
    # E[exp(N(mu, s^2))] = exp(mu + s^2 / 2): 1000 * exp(0.1 + 0.045)
    assert model.mean[0] == pytest.approx(1000 * np.exp(0.145))


def test_history_errors_are_zero_for_flat_demand():
    daily = np.full((2, 1000), 5.0)
    errors = dm.history_log_errors(daily, end=1000)
    np.testing.assert_allclose(errors, 0.0, atol=1e-12)
    # every quarter ahead ends before the hold-out day
    assert dm.origins(1000).max() + dm.QUARTER_DAYS <= 1000


def test_history_errors_measure_a_step_up():
    # Demand doubles on an origin day: that quarter is under-forecast by log 2.
    t = dm.origins(1000)
    step = t[33]
    daily = np.where(np.arange(1000) >= step, 10.0, 5.0)[None, :]
    errors = dm.history_log_errors(daily, end=1000)
    assert errors[0, 33] == pytest.approx(np.log(2))
    assert errors[0, 0] == pytest.approx(0.0)


def test_fit_errors_shrinks_sigma_and_measures_correlation():
    rng = np.random.default_rng(1)
    common = rng.standard_normal(400)
    e = np.stack([common + 0.0 * rng.standard_normal(400), common, 3 * rng.standard_normal(400)])
    mu, sigma, rho = dm.fit_errors(e, shrink=0.5)
    own = e.std(axis=1)
    np.testing.assert_allclose(sigma, 0.5 * own + 0.5 * np.median(own))
    assert mu == pytest.approx(e.mean())
    assert 0 < rho < 1


def test_steady_sellers_drop_items_with_a_gap_or_missing_days():
    end, n = 900, 900
    daily = np.ones((3, n))
    daily[1, 400:440] = 0  # a 40-day gap: one 28-day window has no sale
    daily[2, 100] = np.nan  # not yet listed
    assert dm.steady_sellers(daily, end, history=800).tolist() == [True, False, False]


def test_recent_outage_flags_a_dead_week_even_with_stray_sales():
    daily = np.full((4, 200), 100.0)
    daily[1, 190:197] = [0, 0, 1, 0, 3, 0, 4]  # 8 units in a week vs 700 normal: outage
    daily[2, 180:186] = 0  # 6 dead days: the 7-day window still sells 100
    daily[3, 150:200] = 60.0  # demand fell 40%, but that is demand, not an outage
    assert dm.recent_outage(daily, end=200).tolist() == [False, True, False, False]


def test_select_items_ranks_steady_sellers_by_revenue():
    daily = np.ones((3, 900))
    daily[0] *= 10
    daily[1] *= 20
    daily[1, 880:890] = 0  # top seller, but out of stock at the DC just before the quarter
    top = dm.select_items(daily, price=np.array([1.0, 1.0, 1.0]), end=900, n=2)
    assert top.tolist() == [0, 2]


def test_engine_level_scales_ten_days_to_a_quarter():
    contract = pd.DataFrame(
        {
            "item_id": ["A", "B"],
            "origin": pd.Timestamp("2015-05-25"),
            "horizon_days": 10,
            "mean": [100.0, 20.0],
        }
    )
    level = dm.engine_level(contract, ["B", "A"], pd.Timestamp("2015-05-25"))
    np.testing.assert_allclose(level, [20.0 * 9.1, 100.0 * 9.1])
    with pytest.raises(ValueError, match="missing"):
        dm.engine_level(contract, ["C"], pd.Timestamp("2015-05-25"))


def test_coverage_counts_quantiles(model):
    inside = model.quantile(0.5)
    outside = model.quantile(0.99)
    out = dm.coverage(model, np.array([inside[0], outside[1]]))
    assert out["cover_50"] == 0.5
    assert out["cover_90"] == 0.5


def test_save_and_load_round_trip(tmp_path, model):
    table = pd.DataFrame(
        {"item": model.items, "price": [1.0, 2.0], "level": model.level, "sigma": model.sigma}
    )
    table.attrs.update(mu=model.mu, rho=model.rho, origin="2015-05-25")
    dm.save_items(table, tmp_path)
    back = dm.load_demand_model(tmp_path)
    assert back.items == model.items
    np.testing.assert_allclose(back.mean, model.mean)
    assert back.rho == model.rho
