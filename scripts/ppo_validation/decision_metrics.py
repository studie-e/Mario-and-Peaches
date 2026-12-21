"""Kiểm dữ liệu phân nhánh rồi tính q, H, D, R và khoảng bất định. Chỉ cần NumPy.

    python -m scripts.ppo_validation.decision_metrics --data results/ppo-validation/chi21
    python -m scripts.ppo_validation.decision_metrics --data <thư mục có states.csv và branches.csv của Hiền>

Ghi `metrics.csv`, `rejected.csv` và `summary.json` cạnh dữ liệu.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np

from scripts.ppo_validation.experiment_protocol import ROOT, load

N_ACTIONS = 7
N_BOOT = 10_000


# ---- chỉ số trên một trạng thái ----------------------------------------------------------------

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def wilson(wins, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    q = wins / n
    centre = (q + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # Hai đầu mút đúng bằng 0 và 1 về mặt đại số, tránh sai số làm tròn.
    return 0.0 if wins == 0 else centre - half, 1.0 if wins == n else centre + half


def best(q):
    """Trọng số đều trên các hành động đồng hạng nhất."""
    top = np.isclose(q, q.max())
    return top / top.sum()


def plug_in(y, p):
    q = y.mean(0)
    return float(q.max() - q.min()), float(q.max() - p @ q)


def split_regret(y_select, y_estimate, p):
    """Chọn hành động trên một nhóm seed, đo trên nhóm khác. Có thể âm."""
    q = y_estimate.mean(0)
    return float((best(y_select.mean(0)) - p) @ q)


def cv_regret(y, p):
    if len(y) < 2:
        return float("nan")
    return float(np.mean([split_regret(np.delete(y, k, 0), y[k:k + 1], p) for k in range(len(y))]))


def cv_gap(y):
    """D không thiên cao: chọn hành động tốt nhất và kém nhất trên các seed còn lại, đo hiệu trên seed bị bỏ ra."""
    if len(y) < 2:
        return float("nan")
    gaps = []
    for k in range(len(y)):
        q = np.delete(y, k, 0).mean(0)
        gaps.append((best(q) - best(-q)) @ y[k])
    return float(np.mean(gaps))


def is_important(gap, threshold):
    """gap >= threshold, có bù sai số làm tròn. Ví dụ 0.7 - 0.2 < 0.5 trong số thực máy tính."""
    return float(gap) >= threshold - 1e-9


def bootstrap(y, function, n=N_BOOT, seed=0):
    """Lấy mẫu lại cả hàng seed để giữ tính ghép cặp giữa bảy hành động."""
    rng = np.random.default_rng(seed)
    values = [function(y[rng.integers(0, len(y), len(y))]) for _ in range(n)]
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def mcnemar(a, b):
    """p chính xác hai phía. Trả (a thắng b thua, a thua b thắng, p)."""
    n10, n01 = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    n = n10 + n01
    tail = sum(comb(n, k) for k in range(min(n10, n01) + 1)) / 2 ** n if n else 1.0
    return n10, n01, min(1.0, 2 * tail)


def cochran_permutation(y, n=20_000, seed=0):
    """Bảy hành động có cùng tỷ lệ thắng không? Hoán vị nhãn hành động trong từng seed."""
    rng = np.random.default_rng(seed)
    observed = ((y.sum(0) - y.sum() / y.shape[1]) ** 2).sum()
    # Bước nhỏ để không giữ mảng lớn trong RAM.
    hits = 0
    for _ in range(n):
        columns = rng.permuted(y, axis=1).sum(0)
        hits += ((columns - columns.mean()) ** 2).sum() >= observed - 1e-9
    return float((hits + 1) / (n + 1))


# ---- kiểm dữ liệu --------------------------------------------------------------------------------

def validate(branches, states):
    """Trả ({state_id: {seed: [cờ x 7]}}, danh sách hàng bị loại kèm lý do)."""
    hashes = {s["state_id"]: s["obs_hash"] for s in states if s.get("status", "ok") == "ok"}
    groups, rejected = defaultdict(lambda: defaultdict(list)), []
    for row in branches:
        key = row["state_id"]
        reason = None
        if key not in hashes:
            reason = "trạng thái không có trong states.csv"
        elif row.get("obs_hash") and row["obs_hash"] != hashes[key]:
            reason = "obs_hash khác states.csv"
        elif str(row["valid"]) not in ("1", "True", "true") or row["stop_reason"] == "interrupted":
            reason = "nhánh gián đoạn hoặc valid = 0"
        elif str(row["flag"]) not in ("0", "1") or int(row["action"]) not in range(N_ACTIONS):
            reason = "flag hoặc action sai miền"
        if reason:
            rejected.append(dict(row, reason=reason))
        else:
            groups[key, int(row["continuation_seed"])][int(row["action"])].append(row)
    clean = defaultdict(dict)
    for (key, seed), actions in sorted(groups.items()):
        conflict = False
        for rows in actions.values():
            same = {(r["flag"], r["end_x"], r["steps_left_used"]) for r in rows}
            conflict |= len(same) > 1
            if len(same) == 1:
                rejected += [dict(r, reason="bản trùng y hệt, giữ một dòng") for r in rows[1:]]
        if conflict or len(actions) < N_ACTIONS:
            missing = sorted(set(range(N_ACTIONS)) - set(actions))
            reason = "bản trùng mâu thuẫn, loại cả bộ" if conflict else f"bộ thiếu hành động {missing}"
            rejected += [dict(r[0], reason=reason) for r in actions.values()]
            continue
        clean[key][seed] = [int(actions[a][0]["flag"]) for a in range(N_ACTIONS)]
    return clean, rejected


def state_metrics(state, sets, select=(), estimate=(), n_boot=N_BOOT):
    p = np.array([float(state[f"p{i}"]) for i in range(N_ACTIONS)])
    if not np.isclose(p.sum(), 1, atol=1e-5):
        raise ValueError(f"{state['state_id']}: xác suất cộng lại bằng {p.sum()}")
    p = p / p.sum()
    seeds = sorted(sets)
    y = np.array([sets[s] for s in seeds], dtype=float)
    d, r = plug_in(y, p)
    row = dict(state_id=state["state_id"], checkpoint=state["checkpoint"], episode=state["episode"],
               split=state["split"], step=state["step"], x=state.get("x", ""), sets=len(y))
    for a in range(N_ACTIONS):
        row[f"wins{a}"] = int(y[:, a].sum())
        row[f"q{a}"] = y[:, a].mean()
        row[f"q{a}_low"], row[f"q{a}_high"] = wilson(int(y[:, a].sum()), len(y))
    row.update(H=entropy(p), D=d, R=r, policy_value=float(p @ y.mean(0)))
    row["D_low"], row["D_high"] = bootstrap(y, lambda b: plug_in(b, p)[0], n_boot)
    row["R_low"], row["R_high"] = bootstrap(y, lambda b: plug_in(b, p)[1], n_boot)
    row["D_cv"], row["R_cv"] = cv_gap(y), cv_regret(y, p)
    row.update(R_split="", R_split_low="", R_split_high="", select_sets="", estimate_sets="")
    ys = np.array([sets[s] for s in seeds if s in set(select)], dtype=float)
    ye = np.array([sets[s] for s in seeds if s in set(estimate)], dtype=float)
    if len(ys) and len(ye):
        row["R_split"] = split_regret(ys, ye, p)
        # Hành động đã chọn được giữ cố định. Khoảng này chỉ phản ánh nhóm seed đo.
        row["R_split_low"], row["R_split_high"] = bootstrap(ye, lambda b: split_regret(ys, b, p), n_boot)
        row["select_sets"], row["estimate_sets"] = len(ys), len(ye)
    return row


# ---- tổng hợp nhiều trạng thái -------------------------------------------------------------------

def ranks(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values))
    out[order] = np.arange(len(values))
    for v in np.unique(values):
        out[values == v] = out[values == v].mean()
    return out


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def cluster_interval(rows, function, n=N_BOOT, seed=0):
    """Bootstrap theo lượt gốc, vì hai trạng thái cùng lượt không độc lập."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["episode"]].append(row)
    names, rng = sorted(groups), np.random.default_rng(seed)
    values = [function([r for i in rng.integers(0, len(names), len(names)) for r in groups[names[i]]])
              for _ in range(n)]
    values = [v for v in values if np.isfinite(v)]
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5])) if values else (float("nan"),) * 2


def population(rows, threshold, n_boot=N_BOOT):
    summary = dict(states=len(rows), episodes=len({r["episode"] for r in rows}),
                   important=sum(is_important(r["D"], threshold) for r in rows),
                   important_by_D_cv=sum(is_important(r["D_cv"], threshold) for r in rows))
    questions = {
        "mean_D": lambda s: float(np.mean([r["D"] for r in s])),
        "mean_D_cv": lambda s: float(np.mean([r["D_cv"] for r in s])),
        "mean_R_plugin": lambda s: float(np.mean([r["R"] for r in s])),
        "mean_R_cv": lambda s: float(np.mean([r["R_cv"] for r in s])),
        "spearman_H_D": lambda s: spearman([r["H"] for r in s], [r["D"] for r in s]),
        "spearman_H_R_cv": lambda s: spearman([r["H"] for r in s], [r["R_cv"] for r in s]),
    }
    for name, function in questions.items():
        summary[name] = function(rows)
        summary[name + "_95"] = cluster_interval(rows, function, n_boot)
    # Chọn 20% trạng thái theo entropy có bắt được trạng thái D cao hơn chọn ngẫu nhiên không?
    k = max(1, round(0.2 * len(rows)))
    order = sorted(rows, key=lambda r: r["H"])
    summary["top20"] = dict(k=k, base_rate=summary["important"] / len(rows),
                            entropy_low=sum(is_important(r["D"], threshold) for r in order[:k]) / k,
                            entropy_high=sum(is_important(r["D"], threshold) for r in order[-k:]) / k)
    return summary


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    if not rows:
        path.unlink(missing_ok=True)
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyse(data, plan):
    states, branches = read(data / "states.csv"), read(data / "branches.csv")
    clean, rejected = validate(branches, states)
    case = plan["chi21"]
    rows = []
    summary = dict(branches=len(branches), rejected=dict(Counter(r["reason"] for r in rejected)),
                   not_reached=[s["state_id"] for s in states if s.get("status") == "not_reached"],
                   same_step=[s["state_id"] for s in states if s.get("status") == "same_step"],
                   stop_reasons=dict(Counter(b["stop_reason"] for b in branches)),
                   branch_steps=sum(int(b["steps_left_used"] or 0) for b in branches),
                   # Chi phí nếu phát lại tiền tố cho từng nhánh, và số bước tiền tố thực chạy (một lần mỗi bộ).
                   prefix_steps_if_replayed=sum(int(b["prefix_steps"]) for b in branches),
                   prefix_steps_run=sum({(b["state_id"], b["continuation_seed"]): int(b["prefix_steps"])
                                         for b in branches}.values()),
                   branch_seconds=round(sum(float(b["elapsed_s"]) for b in branches), 1))
    for state in states:
        sets = clean.get(state["state_id"])
        if not sets:
            continue
        chi = state["state_id"] == case["state_id"]
        rows.append(state_metrics(state, sets, case["seeds_select"] if chi else (),
                                  case["seeds_estimate"] if chi else ()))
        if chi:
            y = np.array([sets[s] for s in sorted(sets)])
            a, b = case["contrast"]["original"], case["contrast"]["replacement"]
            n10, n01, pvalue = mcnemar(y[:, a], y[:, b])
            summary["contrast"] = dict(original=a, replacement=b, original_only=n10, replacement_only=n01,
                                       sets=len(y), p_exact=pvalue)
            summary["any_difference_p"] = cochran_permutation(y)
    # Ba ca minh họa đã được chọn sau khi xem kết quả nên không được đưa vào thống kê tổng thể.
    sampled = [r for r in rows if r["split"] not in ("illustration", "demo")]
    if len({r["episode"] for r in sampled}) >= 3:
        summary["population"] = population(sampled, 0.5)
    write(data / "metrics.csv", rows)
    write(data / "rejected.csv", rejected)
    (data / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT, help="nơi có protocol.json")
    args = parser.parse_args()
    rows, summary = analyse(args.data, load(args.root))
    for r in rows:
        print(r["state_id"], "bộ", r["sets"], "| thắng", [r[f"wins{a}"] for a in range(N_ACTIONS)],
              f"| H {r['H']:.3f} D {r['D']:.2f} D_cv {r['D_cv']:.2f} R {r['R']:.2f} R_cv {r['R_cv']:.2f}", r["R_split"])
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
