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


def data(n=12):
    metrics = [dict(state_id=f"s{i}", episode=f"e{i}", split="validation", D_cv=str(float(i % 3 == 0)), H=str(i / n)) for i in range(n)]
    good = [dict(state_id=m["state_id"], split="validation", model="tốt", score=m["D_cv"]) for m in metrics]
    return metrics, good


def test_model_is_compared_with_baselines_on_same_states():
    metrics, good = data()
    rows = {r["model"]: r for r in evaluate(good, metrics, "validation", .5)}
    assert rows["tốt"]["pr_auc"] == 1 and rows["hằng hoặc ngẫu nhiên"]["pr_auc"] == pytest.approx(1 / 3)
    assert rows["tốt"]["conclusive"] == 1 and {"entropy cao", "entropy thấp"} <= set(rows)


def test_missing_or_unknown_states_are_errors_and_small_data_is_flagged():
    metrics, good = data()
    with pytest.raises(ValueError, match="thiếu"):
        evaluate(good[1:], metrics, "validation", .5)
    with pytest.raises(ValueError, match="không có nhãn"):
        evaluate(good, metrics[1:], "validation", .5)
    few, scores = data(4)
    assert evaluate(scores, few, "validation", .5)[0]["conclusive"] == 0


def test_checkpoint_table_keeps_failures_and_pairs_by_train_seed():
    row = lambda arm, seed, wins: dict(arm=arm, train_seed=seed, wins=wins, episodes=60, total_steps=10)
    text = table([row("gốc", 1, 40), row("gốc", 2, 0), row("mới", 1, 50)], "gốc")
    assert "0/60" in text and "thiếu" in text and "| mới | +10 | - | 1 |" in text
