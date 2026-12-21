"""Kiểm tra giao thức trước khi dùng lịch train dài."""
import json

import numpy as np
import pytest
from omegaconf import OmegaConf

from mario_ppo.env import make_env
from scripts.ppo_report import learning, report
from scripts.ppo_review import check_eval
from scripts.ppo_suite import EVAL_SEEDS, jobs, read_csv
from scripts.replay_4_2 import write_csv


def test_review_rejects_wrong_seed_checkpoint_and_rate():
    name = "4-2-A-s11"
    data = dict(seed=2026, episodes=20, steps=[400]*20, x_pos=[3161]*16 + [2000]*4,
                level="4-2", global_step=1003520, mean_x_pos=2928.8, threshold=.8, solved=True,
                flag_rate=.8, noop_steps=np.random.default_rng(2026).integers(0, 31, 20).tolist(),
                checkpoint=f"../{name}/checkpoints/step_001003520.pt")
    assert check_eval(data, name, 2026) == 16
    for key, value in [("seed", 7), ("noop_steps", [0]*20), ("checkpoint", "wrong.pt"),
                       ("steps", [401]*19), ("flag_rate", .83), ("solved", False)]:
        with pytest.raises(ValueError):
            check_eval({**data, key: value}, name, 2026)


def test_seeded_noops_survive_automatic_resets():
    env = make_env("4-2", noop_max=30, seeded_noops=True)
    try:
        for seed in (11, 22, 11):
            expected = np.random.default_rng(seed).integers(0, 31, 10)
            for i, count in enumerate(expected):
                env.reset(seed=seed if i == 0 else None)
                assert env.step(0)[4]["train_noops"] == count
    finally:
        env.close()


def test_paired_configs():
    configs = dict(jobs())
    assert len(configs) == 17
    for seed in (11, 22, 33):
        a, b, c = [configs[f"4-2-{k}-s{seed}"] for k in "ABC"]
        assert a.env.seeded_noops and a.algo.gamma == a.env.gamma == .99
        assert a.env.shaping_progress_bonus == 0
        assert c.env.shaping_progress_cap == 3161
        a.env.shaping_progress_bonus = .01
        c.env.shaping_progress_cap = None
        a.run_dir = c.run_dir = b.run_dir
        assert a == b == c
    assert learning([dict(global_step=10, flag_rate=.1), dict(global_step=20, flag_rate=.9)]) == (.5, 20)


def test_report_complete_matrix_in_temp_folder(tmp_path):
    # Dữ liệu giả giới hạn trong tmp_path, không dùng làm kết quả.
    pytest.importorskip("matplotlib")
    names = []
    for name, cfg in jobs():
        names.append(name)
        run = tmp_path / name
        run.mkdir()
        OmegaConf.save(cfg, run / "config.yaml")
        (run / "trained.json").write_text("{}")
        for seed in EVAL_SEEDS:
            data = dict(seed=seed, episodes=20, flag_rate=.5, x_pos=[3161]*10 + [3550]*10,
                        noop_steps=np.random.default_rng(seed).integers(0, 31, 20).tolist())
            (run / f"eval-{seed}.json").write_text(json.dumps(data))
        write_csv(run / "episodes.csv", [dict(global_step=4096, flag_get=0, warp_steps=12,
                  reason="no_progress", truncated=1, max_x=3540)])
        write_csv(run / "progress.csv", [dict(global_step=4096, flag_rate=0)])
        write_csv(run / "warp_steps.csv", [dict(steps=4096, warp_steps=20)])
        write_csv(run / "reward_stats.csv", [dict(steps=4096, raw_std=1, normalized_std=.5, withheld_bonus=0)])
    (tmp_path / "protocol.json").write_text(json.dumps(dict(jobs=names, eval_seeds=EVAL_SEEDS, episodes=20)))
    report(tmp_path)
    rows = read_csv(tmp_path / "summary-42.csv")
    assert len(rows) == 9 and float(rows[0]["warp_step_rate"]) == pytest.approx(20/4096)
    assert len(read_csv(tmp_path / "paired.csv")) == 6
    assert len(read_csv(tmp_path / "gamma-pairs.csv")) == 8
    assert (tmp_path / "seeds.png").is_file()


def test_published_hash_only_allows_git_line_endings(tmp_path):
    import hashlib
    from scripts.ppo_review import published_hash_matches
    expected = hashlib.sha256(b"key: 123\r\n").hexdigest()
    for ext in (".py", ".yaml", ".npz"):
        path = tmp_path / ("test" + ext)
        path.write_bytes(b"key: 123\n")
        assert published_hash_matches(path, expected) == (ext != ".npz")
        path.write_bytes(b"key: 124\r\n")
        assert not published_hash_matches(path, expected)
