import json

from retrain_loop.cycle import Loop
from retrain_loop.model import ScoringModel


def test_full_cycle_promotes_better_model_and_rolls_back(project):
    p, params = project
    loop = Loop(p, params)
    state = loop.bootstrap()
    assert state["champion_version"] == "1"

    first = loop.run_cycle(1)
    assert not first["decision"]["retrain"]

    second = loop.run_cycle(2)
    assert second["decision"]["retrain"]
    assert second["retraining"]["promoted"]
    assert second["retraining"]["selected"] == "retrained"
    new_version = second["champion_version_after"]
    assert new_version != "1"
    assert loop.registry.version_of("champion") == new_version
    assert loop.registry.version_of("previous") == "1"

    served = ScoringModel.load(p.serving)
    assert served.meta["kind"] == "retrained"
    assert (p.reports / "cycles" / "cycle_02.json").exists()

    assert loop.rollback() == "1"
    assert loop.registry.version_of("champion") == "1"
    assert json.loads(p.state.read_text())["champion_version"] == "1"
