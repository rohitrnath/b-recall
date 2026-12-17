"""Demo workflow DB checks must be None-safe: when the parking save failed (e.g. the LFM backend asked for
clarification), active_parking() is None and the check must report a failed step instead of raising TypeError
(which aborted the lfm / lfm-hybrid workflow jobs with rc 1)."""
from b_recall.demo import parking_steps, saved_bay


class _Repo:
    def __init__(self, rec):
        self.rec = rec

    def active_parking(self):
        return self.rec


def _gt():
    import json
    from conftest import REPO
    return json.loads((REPO / "samples" / "ground_truth.json").read_text())


def test_saved_bay_none_safe():
    assert saved_bay(_Repo(None)) is None
    assert saved_bay(_Repo({"bay": 47})) == 47


def test_parking_db_checks_do_not_crash_when_nothing_saved():
    steps = [s for s in parking_steps(_gt()) if "db" in s]
    assert steps
    for s in steps:
        assert s["db"](_Repo(None)) is False
        assert s["db"](_Repo({"bay": 47})) is True
