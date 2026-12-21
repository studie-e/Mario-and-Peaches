"""Các test chạy ngoại tuyến và không gửi yêu cầu tới Kaggle."""
import json
from types import SimpleNamespace

import pytest

from scripts import kaggle_ppo_queue as queue


def test_submission_detects_throttle_even_with_success_exit(monkeypatch):
    monkeypatch.setattr(queue.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout="Kernel push error: Maximum batch CPU session count of 5 reached."))
    with pytest.raises(queue.Busy):
        queue.call("push")


def test_dispatch_skips_local_and_reserved_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    order = ["first", "second", "third", "fourth", "fifth"]
    state = {k: dict(stage="saved") for k in order}
    (tmp_path / "fifth").mkdir()
    state["fourth"]["stage"] = "submitted"
    assert queue.next_job(state, order, "first") == "third"
    assert queue.next_job(state, order, "second") is None


def test_three_running_jobs_never_submit_more(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "TRACKER", tmp_path / "kaggle.json")
    names = ["A", "B", "C", "D", "E", "F"]
    (tmp_path / "protocol.json").write_text(json.dumps(dict(jobs=names)))
    (tmp_path / "status.json").write_text(json.dumps(dict(stage="train", job="A")))
    state = {k: dict(stage="submitted" if k in "DEF" else "saved", ref=k) for k in names}

    def fake_cli(command, ref):
        assert command == "status"
        return 'has status "KernelWorkerStatus.RUNNING"'

    monkeypatch.setattr(queue, "call", fake_cli)
    assert queue.tick(state)
    assert queue.remaining(state) == ["D", "E", "F"]
    assert all(state[k]["remote"] == "RUNNING" for k in "DEF")
    state["C"]["stage"] = "waiting"
    monkeypatch.setattr(queue, "checked_submission", lambda name, job: (tmp_path, "ref-C"))

    def throttle(command, *args):
        if command == "push":
            assert args[0] == "--no-run"
            raise queue.Busy("429")
        return 'has status "KernelWorkerStatus.RUNNING"'

    monkeypatch.setattr(queue, "call", throttle)
    assert queue.tick(state)
    assert state["C"]["stage"] == "waiting" and state["C"]["warning"] == "429"
    monkeypatch.setattr(queue, "call", lambda cmd, *args: "successfully saved without running ref-C"
                        if cmd == "push" else 'has status "KernelWorkerStatus.RUNNING"')
    assert queue.tick(state)
    assert state["C"]["stage"] == "saved" and "warning" not in state["C"]


def test_untrusted_kernel_metadata_stops_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "OUT", tmp_path)
    folder = tmp_path / "kernels" / "4-2-A-s22"
    folder.mkdir(parents=True)
    (folder / "kernel-metadata.json").write_text(json.dumps(dict(
        id=queue.USER + "/ppo-team10-4-2-a-s22-20261220", is_private=False)))
    with pytest.raises(ValueError):
        queue.checked_folder("4-2-A-s22")


def test_import_only_verified_outputs_and_never_replace_run(tmp_path, monkeypatch):
    import torch
    from omegaconf import OmegaConf
    from scripts import import_kaggle_ppo as ingest
    from scripts.ppo_suite import jobs, digest

    name = "4-2-C-s33"
    cfg = dict(jobs())[name]
    root, remote = tmp_path / "test", tmp_path / "remote"
    (root / "configs").mkdir(parents=True)
    (remote / "checkpoints").mkdir(parents=True)
    OmegaConf.save(cfg, root / "configs" / (name + ".yaml"))
    OmegaConf.save(cfg, remote / "config.yaml")
    (root / "status.json").write_text(json.dumps({"job": "4-2-A-s11"}))
    (root / "protocol.json").write_text(json.dumps({"jobs": ["4-2-A-s11", name]}))
    for file in ("episodes.csv", "evals.csv", "progress.csv", "warp_steps.csv", "reward_stats.csv", "extra.py"):
        (remote / file).write_text("fixture")
    for step in (503808, 1003520):
        ck = remote / "checkpoints" / f"step_{step:09d}.pt"
        torch.save(dict(global_step=step, config=OmegaConf.to_container(cfg),
                        model={"x": torch.ones(1)}), ck)
    monkeypatch.setattr(ingest, "build", lambda *args: (dict(hashes={}, packages={}), {}))
    monkeypatch.setattr(ingest, "check_logs", lambda *args: None)
    meta = dict(name=name, hashes={}, versions={}, sha256="incorrect")
    (remote / "kaggle-run.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="hash"):
        ingest.import_run(remote, root)
    assert not (root / name).exists()
    meta["sha256"] = digest(ck)
    (remote / "kaggle-run.json").write_text(json.dumps(meta))
    ingest.import_run(remote, root)
    marker = json.loads((root / name / "trained.json").read_text())
    assert marker["sha256"] == digest(root / name / "checkpoints" / ck.name)
    assert not (root / name / "extra.py").exists()
    with pytest.raises(FileExistsError):
        ingest.import_run(remote, root)
