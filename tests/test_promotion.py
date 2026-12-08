from retrain_loop.promotion import promotion_decision

CFG = {
    "min_recent_gain": 0.01,
    "max_holdout_degradation": 0.02,
    "max_holdout_degradation_alert": 0.05,
    "max_auc_drop": 0.005,
    "max_fairness_gap_increase": 0.05,
}


def scores(recent, holdout, auc=0.78, gap=0.2):
    return {
        "recent": {"cost": recent},
        "holdout": {"cost": holdout, "auc": auc, "fairness_gap": gap},
    }


def test_better_challenger_is_promoted():
    ok, _ = promotion_decision(scores(0.60, 0.50), scores(0.55, 0.50), CFG)
    assert ok


def test_no_gain_on_recent_period_blocks():
    ok, checks = promotion_decision(scores(0.60, 0.50), scores(0.598, 0.50), CFG)
    assert not ok
    assert checks[0].startswith("KO")


def test_holdout_regression_blocks_unless_alert():
    champion, challenger = scores(0.60, 0.50), scores(0.55, 0.52)
    assert not promotion_decision(champion, challenger, CFG)[0]
    assert promotion_decision(champion, challenger, CFG, performance_alert=True)[0]


def test_auc_drop_and_fairness_block():
    assert not promotion_decision(scores(0.6, 0.5), scores(0.5, 0.5, auc=0.77), CFG)[0]
    assert not promotion_decision(scores(0.6, 0.5), scores(0.5, 0.5, gap=0.3), CFG)[0]
