import numpy as np
import pandas as pd

from src.decision_curve import decision_curve_repeat, flagged_outcomes, net_benefit


def test_net_benefit_of_flagging_no_one_is_zero():
    t, e = np.array([1.0, 30.0]), np.array([1, 0])
    assert net_benefit(t, e, np.zeros(2, dtype=bool), 12.0, 0.1) == 0.0


def test_net_benefit_counts_a_death_before_hcc_as_a_false_positive():
    # Without censoring by 12 months: one HCC, one death, two event-free.
    t = np.array([2.0, 3.0, 30.0, 30.0])
    e = np.array([1, 2, 0, 0])
    odds = 0.05 / 0.95
    flag = np.array([True, True, False, False])
    assert np.isclose(net_benefit(t, e, flag, 12.0, odds), 1 / 4 - 1 / 4 * odds)
    assert np.allclose(flagged_outcomes(t, e, flag, 12.0), (1 / 4, 1 / 4))
    # Flagging everyone is treat-all: the incidence minus the rest at the odds.
    everyone = np.ones(4, dtype=bool)
    assert np.isclose(net_benefit(t, e, everyone, 12.0, odds), 1 / 4 - 3 / 4 * odds)


def test_decision_curve_repeat_gives_every_marker_at_every_threshold():
    rng = np.random.default_rng(0)
    n = 600
    p = rng.dirichlet([8, 1, 2], n)
    risk = p[:, 1] + rng.normal(0, 0.02, n)
    t = rng.exponential(60 / (1 + 20 * risk))
    e = np.where(t < 36, rng.choice([1, 2], n, p=[0.4, 0.6]), 0)
    d = pd.DataFrame(
        {
            "person_id": np.arange(n),
            "fold": np.arange(n) % 5,
            "p_free": p[:, 0],
            "p_hcc": p[:, 1],
            "p_death": p[:, 2],
            "score": risk + rng.normal(0, 0.05, n),
            "t_months": np.minimum(t, 36.0),
            "event": e,
        }
    )
    cfg = {"horizons_months": [6, 12]}
    out = decision_curve_repeat(d, "score", cfg, [0.01, 0.05], 0, None)
    out = out["decision_curve"]
    assert set(out["marker"]) == {"treat_all", "ebm", "score"}
    assert len(out) == 2 * 2 * 3
    assert out["net_benefit"].notna().all()
    assert (out.loc[out["marker"] == "treat_all", "avoided"] == 0).all()
