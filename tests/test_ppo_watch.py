import json
from types import SimpleNamespace

import pytest

from scripts import ppo_watch as monitor


@pytest.mark.parametrize("result,expected", [(0, "needs_content_review"), (1, "check_failed")])
def test_only_tests_and_replay_when_complete(tmp_path, monkeypatch, result, expected):
    commands = []

    def run(cmd, **kwargs):
        commands.append(cmd[3:])
        return SimpleNamespace(returncode=result)

    monkeypatch.setattr(monitor.subprocess, "run", run)
    assert monitor.verify(tmp_path, dict(trained=16, graded=960)) == 1
    assert not commands
    assert monitor.verify(tmp_path, dict(trained=17, graded=1020)) == result
    assert commands == [["pytest", "-q", "tests"], ["scripts.ppo_review", "--root", str(tmp_path), "--replay"]]
    assert json.loads((tmp_path / "watch.json").read_text())["review"] == expected


def test_stopped_queue_does_not_restart(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    monkeypatch.setattr(monitor, "snapshot", lambda root: dict(stage="train", queue_active=False))
    monkeypatch.setattr(monitor.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected command"))
    assert monitor.watch(tmp_path) == 1
    assert json.loads((tmp_path / "watch.json").read_text())["review"] == "queue_stopped"
