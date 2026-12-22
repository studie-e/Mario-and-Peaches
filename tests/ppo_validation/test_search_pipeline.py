"""Đi hết init → random → bayes → final → report với bản train và bộ chấm GIẢ. Không train."""
import csv
import json
from pathlib import Path

import pytest

from scripts.ppo_validation import bayesian_search as bo
from scripts.ppo_validation.experiment_protocol import PROTOCOL

HOURS = bo.Clock(10_000)


def write_csv(path, row):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


@pytest.fixture
def fake(monkeypatch):
    """Thay lệnh con bằng tệp có cùng định dạng. Điểm chỉ phụ thuộc lr."""
    log = []

    def run_commands(commands):
        for args, _ in commands:
            args = [str(a) for a in args]
            log.append(args)
            if args[1] == "mario_ppo.train":
                o = dict(a.split("=", 1) for a in args if "=" in a)
                run = Path(o["run_dir"])
                (run / "checkpoints").mkdir()
                (run / "checkpoints" / "step_1.pt").write_text(o["algo.lr"])
                write_csv(run / "progress.csv", dict(global_step=o["algo.total_steps"], sps=80, lr=o["algo.lr"], approx_kl=.01,
                                                     clipfrac=.1, entropy=.5, value_loss=.1, flag_rate=.2))
                write_csv(run / "episodes.csv", dict(reason="no_progress"))
                write_csv(run / "warp_steps.csv", dict(warp_steps=1, steps=10))
            else:
                n = int(args[args.index("--episodes") + 1])
                lr = float(Path(args[args.index("--ckpt") + 1]).read_text())
                Path(args[args.index("--out") + 1]).write_text(json.dumps(dict(
                    flag_rate=round(n * min(1, 1e-4 / lr)) / n, episodes=n, mean_x_pos=1.0, steps=[10] * n, noop_steps=[1] * n)))
    monkeypatch.setattr(bo, "run_commands", run_commands)
    monkeypatch.setattr(bo, "start_checkpoint", lambda root, plan: "start.pt")
    return log


def search(root, stage, only=None, clock=HOURS):
    return bo.search_stage(root, stage, PROTOCOL, clock, 602112, 20, only)


def test_parallel_shards_then_bayes_final_and_report(tmp_path, fake):
    for stage in ("init", "random"):
        for only in ([3, 4], [0, 1, 2]):  # thứ tự phiên không quan trọng
            assert search(tmp_path, stage, only)
    assert search(tmp_path, "bayes")
    trained = sum(a[1] == "mario_ppo.train" for a in fake)
    assert trained == 15
    search(tmp_path, "init"), search(tmp_path, "bayes")
    assert sum(a[1] == "mario_ppo.train" for a in fake) == trained, "Lượt đã xong không được chạy lại"
    seeds = {s: [t["train_seed"] for t in bo.finished(tmp_path, s)] for s in ("init", "bayes", "random")}
    assert seeds["init"] == list(range(1000, 1005)) and seeds["bayes"] == seeds["random"] == list(range(1005, 1010))

    chosen = bo.choose(tmp_path, PROTOCOL)
    assert chosen["bayes"]["config"][bo.LR] < PROTOCOL["search"]["baseline"][bo.LR]
    for seed in PROTOCOL["final_eval"]["train_seeds"]:
        assert bo.final_stage(tmp_path, PROTOCOL, HOURS, seed, 1003520, 20)
    used = {a[a.index("--seed") + 1] for a in fake if a[1] == "mario_ppo.evaluate" and "final-" in a[3]}
    assert used == {str(s) for s in PROTOCOL["final_eval"]["eval_seeds"]}
    bo.report(tmp_path, PROTOCOL)
    text = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert "Chấm cuối trên seed mới" in text and "chưa chạy" not in text and "Chưa đủ" not in text
    assert text.count("| bayes trừ baseline | +") == 1
    assert len((tmp_path / "trials.csv").read_text(encoding="utf-8").splitlines()) == 1 + 15 + 9


def test_final_baseline_and_random_run_while_bayes_searches(tmp_path, fake):
    for stage in ("init", "random"):
        assert search(tmp_path, stage)
    seed = PROTOCOL["final_eval"]["train_seeds"][0]
    with pytest.raises(ValueError, match="bayes 0/5"):
        bo.final_stage(tmp_path, PROTOCOL, HOURS, seed, 1003520, 20)
    assert bo.final_stage(tmp_path, PROTOCOL, HOURS, seed, 1003520, 20, ["baseline", "random"])
    early = {p.name for p in (tmp_path / "trials").glob("final-*")}
    assert early == {f"final-baseline-s{seed}", f"final-random-s{seed}"}
    trained = sum(a[1] == "mario_ppo.train" for a in fake)

    # Bayes cho cùng dữ liệu với random nên chọn đúng cấu hình random: phải dùng lại, không train thêm.
    for j, c in enumerate(bo.random_configs(PROTOCOL["search"])):
        src = tmp_path / "trials" / f"random-{j}" / "trial.json"
        t = json.loads(src.read_text())
        (tmp_path / "trials" / f"bayes-{j}").mkdir()
        (tmp_path / "trials" / f"bayes-{j}" / "trial.json").write_text(json.dumps(dict(t, name=f"bayes-{j}", stage="bayes")))
    assert bo.final_stage(tmp_path, PROTOCOL, HOURS, seed, 1003520, 20)
    assert sum(a[1] == "mario_ppo.train" for a in fake) == trained
    bayes = json.loads((tmp_path / "trials" / f"final-bayes-s{seed}" / "trial.json").read_text())
    assert bayes["reused_from"] == f"final-random-s{seed}"
    for arm in ("baseline", "random"):
        assert "reused_from" not in json.loads((tmp_path / "trials" / f"final-{arm}-s{seed}" / "trial.json").read_text())


def test_bayes_needs_all_initial_points_and_cannot_be_split(tmp_path, fake):
    search(tmp_path, "init", [0, 1])
    with pytest.raises(ValueError, match="cần đủ 5"):
        search(tmp_path, "bayes")
    with pytest.raises(ValueError, match="lần lượt"):
        search(tmp_path, "bayes", [0])


def test_session_stops_before_starting_a_trial_it_cannot_finish(tmp_path, fake):
    assert not search(tmp_path, "init", clock=bo.Clock(1))
    assert not fake


def test_half_finished_trial_is_kept_aside_and_rerun(tmp_path, fake):
    (tmp_path / "trials" / "init-0").mkdir(parents=True)
    (tmp_path / "trials" / "init-0" / "progress.csv").write_text("dở dang")
    search(tmp_path, "init", [0])
    assert (tmp_path / "trials" / "init-0" / "trial.json").exists()
    assert len(list((tmp_path / "partial").iterdir())) == 1
