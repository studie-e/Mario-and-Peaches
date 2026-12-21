"""Seed và tập dữ liệu trong giao thức không được chồng nhau."""
from scripts.ppo_validation.experiment_protocol import PROTOCOL


def test_splits_and_seeds_never_overlap():
    s = PROTOCOL["splits"]
    ranges = sorted(s[k]["prefix_seeds"] for k in ("discovery", "validation", "final"))
    assert all(a[1] < b[0] for a, b in zip(ranges, ranges[1:]))
    low, high = s["validation"]["prefix_seeds"]
    assert all(low <= x <= high for x in PROTOCOL["validation_sample"]["prefix_seeds"])
    holdout = s["final"]["holdout_checkpoint"]
    assert holdout not in s["discovery"]["checkpoints"] + s["validation"]["checkpoints"]
    chi = PROTOCOL["chi21"]
    assert not set(chi["seeds_select"]) & set(chi["seeds_estimate"])
    search, final = PROTOCOL["search"], PROTOCOL["final_eval"]
    used = {2026, 123, 731, 11, 22, 33}
    groups = [used, set(search["train_seeds"]), set(search["validation"]["seeds"]),
              set(final["train_seeds"]), set(final["eval_seeds"])]
    assert sum(map(len, groups)) == len(set().union(*groups))
