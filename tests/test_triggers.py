from retrain_loop.triggers import decide

CFG = {"cost_tolerance": 0.10, "min_labels": 100, "max_cycles_without_retrain": 3}
NO_DRIFT = {"dataset_drift": False, "n_drifted": 0, "n_columns": 10, "key_features_drifted": []}


def test_no_trigger():
    d = decide(NO_DRIFT, 0.50, 1000, 0.50, 0, CFG)
    assert not d.retrain


def test_key_feature_drift_triggers():
    drift = {**NO_DRIFT, "key_features_drifted": ["EXT_SOURCE_3"]}
    assert decide(drift, 0.50, 1000, 0.50, 0, CFG).retrain


def test_cost_trigger_needs_enough_labels():
    assert not decide(NO_DRIFT, 0.70, 50, 0.50, 0, CFG).retrain
    d = decide(NO_DRIFT, 0.70, 500, 0.50, 0, CFG)
    assert d.retrain and d.performance_alert


def test_calendar_trigger():
    assert decide(NO_DRIFT, 0.50, 1000, 0.50, 3, CFG).retrain
