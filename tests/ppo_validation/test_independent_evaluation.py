"""Chấm dự đoán và checkpoint. Dữ liệu trong tệp này là giả."""
import pytest

from scripts.ppo_validation.evaluate_checkpoints import table
from scripts.ppo_validation.evaluate_predictions import average_precision, evaluate, top_share


def test_average_precision_known_values():
    assert average_precision([1, 0, 1, 0], [4, 3, 2, 1]) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision([1, 0, 0, 0], [0, 0, 0, 0]) == pytest.approx(.25)  # điểm hằng cho đúng tỷ lệ nền


def test_top_share_with_ties():
    assert top_share([1, 0, 0, 0, 0], [5, 4, 3, 2, 1]) == 1
    assert top_share([1, 0, 0, 0, 0], [0] * 5) == pytest.approx(.2)


def data(n=12, split="validation"):
    metrics = [dict(state_id=f"s{i}", episode=f"e{i}", split=split, D=str(float(i % 3 == 0)), D_cv="0", H=str(i / n),
                    checkpoint="B33" if split == "test" and i % 4 == 3 else "B11") for i in range(n)]
    good = [dict(state_id=m["state_id"], split=split, model="tốt", score=m["D"], predicted_D=m["D"]) for m in metrics]
    return metrics, good


def test_model_is_compared_with_baselines_on_same_states():
    metrics, good = data()
    train = [dict(metrics[0], state_id="t", split="train", D="0.5")]
    rows = {r["model"]: r for r in evaluate(good, metrics + train, "validation", .5, 50)}
    constant = rows["hằng hoặc ngẫu nhiên"]
    assert rows["tốt"]["pr_auc"] == 1 and constant["pr_auc"] == pytest.approx(1 / 3)
    assert rows["tốt"]["mae_D"] == 0 and constant["mae_D"] == .5
    assert rows["tốt"]["conclusive"] == 1 and {"entropy cao", "entropy thấp"} <= set(rows)


def test_test_split_reports_unseen_checkpoint_separately():
    metrics, good = data(28, "test")
    rows = {r["group"]: r for r in evaluate(good, metrics, "test", .5, 50) if r["model"] == "tốt"}
    assert {k: (r["episodes"], r["conclusive"]) for k, r in rows.items()} == {
        "tất cả": (28, 1), "checkpoint đã gặp": (21, 1), "checkpoint chưa gặp": (7, 0)}


def test_missing_states_are_errors_excluded_states_are_counted_and_small_data_is_flagged():
    metrics, good = data()
    with pytest.raises(ValueError, match="thiếu"):
        evaluate(good[1:], metrics, "validation", .5, 50)
    with pytest.raises(ValueError, match="thiếu"):
        evaluate([dict(good[0], predicted_D="")] + good[1:], metrics, "validation", .5, 50)
    assert evaluate(good, metrics[1:], "validation", .5, 50)[0]["unlabelled_predictions"] == 1
    few, scores = data(4)
    assert evaluate(scores, few, "validation", .5, 50)[0]["conclusive"] == 0


def test_checkpoint_table_keeps_failures_and_pairs_by_train_seed():
    row = lambda arm, seed, wins: dict(arm=arm, train_seed=seed, wins=wins, episodes=60, total_steps=10)
    text = table([row("gốc", 1, 40), row("gốc", 2, 0), row("mới", 1, 50)], "gốc")
    assert "0/60" in text and "thiếu" in text and "| mới trừ gốc | +10 | - | 1 | 1/1 |" in text


def chi_output(tmp_path, lock, skip=(), corrupt=()):
    """Giả output Kaggle của Chi: mỗi bản một kaggle-run.json và một checkpoint."""
    import hashlib, json
    for arm in lock["checkpoints"]["arms"]:
        for seed in lock["checkpoints"]["train_seeds"]:
            if (arm, seed) in skip:
                continue
            run = tmp_path / "chi" / "runs" / f"{arm}-s{seed}"
            (run / "checkpoints").mkdir(parents=True)
            data = f"{arm}{seed}".encode()
            (run / "checkpoints" / "step_000008192.pt").write_bytes(data + (b"x" if (arm, seed) in corrupt else b""))
            (run / "kaggle-run.json").write_text(json.dumps(dict(
                variant=arm, train_seed=seed, global_step=8192, checkpoint_sha256=hashlib.sha256(data).hexdigest())))
    return tmp_path / "chi"


def test_round3_lock_matches_chi_protocol_and_final_seeds():
    from scripts.ppo_validation.evaluate_checkpoints import load_holdout
    from scripts.ppo_validation.experiment_protocol import ROOT, load
    lock = load_holdout(ROOT, load(ROOT))
    assert lock["evaluation"]["eval_seeds"] == [9001, 9002, 9003]
    assert all(a == "learned_beta" for a, _ in lock["comparisons"])
    assert {b for _, b in lock["comparisons"]} == {"ppo_original", "shuffled", "fixed_mean_train"}


def test_chi_output_needs_all_fifteen_matching_checkpoints(tmp_path):
    import json
    from scripts.ppo_validation.evaluate_checkpoints import runs_from_chi
    from scripts.ppo_validation.experiment_protocol import ROOT
    lock = json.loads((ROOT / "round3_holdout.json").read_text(encoding="utf-8"))
    runs = runs_from_chi(chi_output(tmp_path / "ok", lock), lock)
    assert len(runs) == 15 and runs[0]["arm"] == "ppo_original" and {r["train_steps"] for r in runs} == {8192}
    with pytest.raises(ValueError, match="Thiếu"):
        runs_from_chi(chi_output(tmp_path / "thieu", lock, skip={("shuffled", 22)}), lock)
    with pytest.raises(ValueError, match="SHA-256"):
        runs_from_chi(chi_output(tmp_path / "sai", lock, corrupt={("learned_beta", 33)}), lock)


def test_round3_table_lists_each_locked_pair():
    row = lambda arm, seed, wins: dict(arm=arm, train_seed=seed, wins=wins, episodes=60, total_steps=8192)
    rows = [row(a, s, w) for a, w in (("ppo_original", 10), ("shuffled", 12), ("learned_beta", 15)) for s in (11, 22, 33)]
    text = table(rows, "ppo_original", [("learned_beta", "ppo_original"), ("learned_beta", "shuffled")])
    assert "| learned_beta trừ ppo_original | +5 | +5 | +5 | 3 | 3/3 |" in text
    assert "| learned_beta trừ shuffled | +3 | +3 | +3 | 3 | 3/3 |" in text and "shuffled trừ" not in text
