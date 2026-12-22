"""Tập giữ riêng 2. Dữ liệu trong tệp này là giả, trừ bảng lượt đã khóa."""
import csv
import json

import numpy as np
import pytest

from scripts.ppo_validation import holdout2 as h
from scripts.ppo_validation.evaluate_predictions import average_precision as reference_ap
from scripts.ppo_validation.train_test_sampling import TABLE


def test_episode_table_is_balanced_and_uses_unused_seeds():
    rows = h.episodes()
    assert len(rows) == 48 and [r["prefix_seed"] for r in rows] == list(range(54000, 54048))
    assert {n: sum(r["checkpoint"] == n for r in rows) for n in h.ORDER} == dict.fromkeys(h.ORDER, 6)
    assert all(400 <= a < 1700 <= b < 2900 for a, b in (r["marks"] for r in rows))
    with TABLE.open(encoding="utf-8") as stream:
        used = {int(r["prefix_seed"]) for r in csv.DictReader(stream)}
    used |= set(range(52000, 52024)) | set(range(53000, 53032))  # Wave 2 A11/A33 và bổ sung của Hiền
    assert not used & {r["prefix_seed"] for r in rows}
    assert not set(h.SEEDS) & set(range(4701, 4711))
    assert h.episodes() == rows


def test_groups_cover_every_checkpoint_once():
    assert sorted(c for v in h.GROUPS.values() for c in v) == sorted(h.ORDER)


def test_vectorised_ap_matches_existing_scorer():
    rng = np.random.default_rng(1)
    for _ in range(200):
        y = rng.integers(0, 2, 15)
        s = rng.integers(0, 5, 15).astype(float)  # nhiều điểm hòa
        if y.sum():
            assert h.average_precision(y, s) == pytest.approx(reference_ap(y, s))
    assert np.isnan(h.average_precision([0, 0], [1, 2]))


def test_locked_protocol_in_repo_matches_code():
    data = h.load_plan()
    assert data["owner"] == "Cúc" and set(data["checkpoint_sha256"]) == set(h.ORDER)


def test_changed_table_is_refused(tmp_path):
    h.lock(tmp_path, hashes=False)
    with pytest.raises(FileExistsError):
        h.lock(tmp_path, hashes=False)
    h.load_plan(tmp_path)
    path = tmp_path / "episodes.csv"
    path.write_text(path.read_text().replace("54000", "54100", 1))
    with pytest.raises(ValueError, match="episodes.csv"):
        h.load_plan(tmp_path)


def entry(states):
    return dict(sha256="ab" * 32, train_states=states)


def test_manifest_rejects_reserved_data():
    models = dict.fromkeys(h.REQUIRED)
    ok = {"mlp_cu": entry(["B11-50000-1"]), "mlp_cu_moi": entry(["B11-50000-1", "A11-53000-1", "A33-52012-2"])}
    assert h.check_manifest({"models": ok}, models) == []
    for bad in ("B33-70003-1", "C22-53000-1", "A22-60000-1", "B11-54001-1", "C11-70001-1"):
        problems = h.check_manifest({"models": dict(ok, mlp_cu_moi=entry(["B11-50000-1", bad]))}, models)
        assert problems and bad in problems[0]
    problems = h.check_manifest({"models": dict(ok, mlp_cu_moi=entry(["A11-53000-1"]))}, models)
    assert "thiếu 1 trạng thái" in problems[0]


def truth(n_episodes=4, positive_every=3):
    rows, k = [], 0
    for ck in h.ORDER:
        for e in range(n_episodes):
            for m in (1, 2):
                k += 1
                d = 0.6 if k % positive_every == 0 else 0.1
                rows.append(dict(state_id=f"{ck}-{e}-{m}", checkpoint=ck, episode=f"{ck}-{e}", D=d, D_cv=d, H=k % 7 / 7))
    return rows


def test_score_table_pairs_models_and_flags_small_groups():
    rows = truth()
    perfect = {r["state_id"]: r["D"] for r in rows}
    noise = {r["state_id"]: float(i % 5) for i, r in enumerate(rows)}
    scores, contrasts = h.score_table(rows, {"mlp_cu": noise, "mlp_cu_moi": perfect}, .5, n_boot=300)
    get = {(s["group"], s["label"], s["model"]): s for s in scores}
    assert get["tất cả", "D", "mlp_cu_moi"]["value"] == 1
    assert get["tất cả", "D", "tỷ lệ dương"]["value"] == pytest.approx(21 / 64)
    main = next(c for c in contrasts if c["primary"])
    assert main["contrast"] == "mlp_cu_moi - mlp_cu" and main["verdict"] == "tăng" and main["low"] > 0
    # 4 lượt gốc mỗi checkpoint: nhóm 'thêm mới' chỉ có 8 lượt nên không kết luận
    assert {c["verdict"] for c in contrasts if c["group"] == "thêm mới"} == {"thiếu dữ liệu"}
    same, = [c for c in h.score_table(rows, {"mlp_cu": noise, "mlp_cu_moi": noise}, .5, n_boot=100)[1]
             if c["primary"]]
    assert (same["delta"], same["low"], same["high"], same["verdict"]) == (0, 0, 0, "chưa phân biệt được")
    with pytest.raises(ValueError, match="thiếu"):
        h.score_table(rows[1:] + [dict(rows[0], state_id="khác")], {"mlp_cu": noise, "mlp_cu_moi": noise}, .5, n_boot=10)


def test_bootstrap_keeps_checkpoint_composition():
    rows = truth()
    reps = h.draws([r["checkpoint"] for r in rows], [r["episode"] for r in rows], 50, 0)
    assert all(len(rep[ck]) == 8 for rep in reps for ck in h.ORDER)


def fake_collection(folder, flags):
    """Một trạng thái cho mỗi lượt trong bảng. flags(i) trả cờ của bảy hành động."""
    folder.mkdir(parents=True)
    states, branches = [], []
    for i, r in enumerate(h.episodes()):
        sid = f"{r['checkpoint']}-{r['prefix_seed']}-1"
        p = np.full(7, 1 / 7) if i % 2 else np.array([.94] + [.01] * 6)
        states.append(dict(state_id=sid, checkpoint=r["checkpoint"], episode=1, prefix_seed=r["prefix_seed"], noops=0,
                           step=10, obs_hash=f"h{i}", split=h.SPLIT, **{f"p{a}": p[a] for a in range(7)}, entropy=0,
                           critic=0, proposed=0, x=500, y=79, target_x=r["marks"][0], status="ok", control_flag=1,
                           control_steps=1, control_x=1, control_reason="flag"))
        branches += [dict(state_id=sid, continuation_seed=s, action=a, flag=flags(i)[a], end_x=1, steps_left_used=1,
                          prefix_steps=9, elapsed_s=0, stop_reason="flag", valid=1, obs_hash=f"h{i}")
                     for s in h.SEEDS for a in range(7)]
    for name, rows in (("states.csv", states), ("branches.csv", branches)):
        with (folder / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(folder / "features.npz", state_id=np.array([s["state_id"] for s in states]),
                        features=np.zeros((len(states), 512), np.float32))
    return states


def test_export_lock_and_score_once(tmp_path):
    public, data = tmp_path / "public", tmp_path / "data"
    h.lock(public, hashes=False)
    important = lambda i: [1, 0, 0, 0, 0, 0, 0] if i % 3 == 0 else [1] * 7
    states = fake_collection(data, important)
    (tmp_path / "other").mkdir()
    with (tmp_path / "other" / "states.csv").open("w", encoding="utf-8") as stream:
        stream.write("state_id,obs_hash,status\nB11-50000-1,h0,ok\n")  # ảnh trùng dữ liệu cũ
    exported = tmp_path / "for-linh"
    manifest = h.export([data], exported, public)
    assert manifest["states"] == 48
    assert "control_flag" not in (exported / "states.csv").read_text().splitlines()[0]
    with (tmp_path / "predictions.csv").open("w", encoding="utf-8") as stream:
        stream.write("state_id,split,model,score\n")
        for i, s in enumerate(states):
            stream.write(f"{s['state_id']},{h.SPLIT},mlp_cu,{i % 4}\n{s['state_id']},{h.SPLIT},mlp_cu_moi,{int(i % 3 == 0)}\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"models": {
        "mlp_cu": entry(["B11-50000-1"]), "mlp_cu_moi": entry(["B11-50000-1", "A11-53000-1"])}}))
    args = [[data], [tmp_path / "other", data], tmp_path / "predictions.csv", tmp_path / "manifest.json", tmp_path / "private"]
    with pytest.raises(FileNotFoundError, match="Chưa khóa"):
        h.score(*args, folder=public, n_boot=50)
    lock_info = h.lock_predictions(tmp_path / "predictions.csv", tmp_path / "manifest.json", public,
                                   expected=[s["state_id"] for s in states])
    assert lock_info["models"]["mlp_cu_moi"]["train_checkpoints"] == ["A11", "B11"]
    scores, contrasts, counts = h.score(*args, folder=public, n_boot=50)
    assert {c["checkpoint"]: c["excluded"] for c in counts}["B11"] == 1  # h0 bị loại vì trùng ảnh
    assert sum(c["scored_states"] for c in counts) == 47
    assert next(c for c in contrasts if c["primary"])["delta"] > 0
    assert "Kết luận chính" in (public / "RESULTS.md").read_text(encoding="utf-8")
    assert (tmp_path / "private" / "metrics.csv").exists() and not (public / "metrics.csv").exists()
    with pytest.raises(FileExistsError, match="đã mở"):
        h.score(*args, folder=public, n_boot=50)


def test_changed_predictions_after_lock_are_refused(tmp_path):
    public = tmp_path / "public"
    h.lock(public, hashes=False)
    p, m = tmp_path / "p.csv", tmp_path / "m.json"
    p.write_text(f"state_id,split,model,score\nx,{h.SPLIT},mlp_cu,1\nx,{h.SPLIT},mlp_cu_moi,1\n")
    m.write_text(json.dumps({"models": {"mlp_cu": entry(["B11-50000-1"]), "mlp_cu_moi": entry(["B11-50000-1"])}}))
    with pytest.raises(ValueError, match="1/2"):
        h.lock_predictions(p, m, public, expected=["x", "y"])
    h.lock_predictions(p, m, public, expected=["x"])
    p.write_text(p.read_text().replace(",1\n", ",0\n", 1))
    with pytest.raises(ValueError, match="khác bản đã khóa"):
        h.score([tmp_path], [], p, m, tmp_path / "private", folder=public, n_boot=10)
