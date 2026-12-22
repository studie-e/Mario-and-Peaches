"""Verify and compare completed pilots, without reading held-out Wave 1 labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.hien_beta_pilot import ARMS, SEEDS, VALIDATION, portable_score
from scripts.ppo_validation.decision_metrics import (
    cluster_interval,
    cv_gap,
    cv_regret,
    plug_in,
    read,
    validate,
    write,
)
from scripts.ppo_validation.evaluate_predictions import average_precision

ROOT = Path("results/ppo-adaptive/hien-v2/wave2")


def require(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive(folder, dest, relative_paths):
    """Keep a small, reproducible evidence set. Exclude optimizer states and checkpoints."""
    for name in relative_paths:
        src, dst = folder / name, dest / name
        if src.is_symlink() or src.suffix not in {".json", ".csv", ".npz"}:
            raise ValueError(name)
        dst.parent.mkdir(exist_ok=True, parents=True)
        content = src.read_bytes()
        if src.suffix in {".json", ".csv"}:
            content = content.replace(b"\r\n", b"\n")
        if dst.exists():
            require(content == dst.read_bytes(), f"Conflicting results {name}")
        else:
            dst.write_bytes(content)


def pilot(folder, seed):
    reports = load(folder / "summary.json")
    require([r["arm"] for r in reports] == list(ARMS), "Incomplete arms")
    first = []
    for r in reports:
        name = r["arm"]
        logs = load(folder / name / "updates.json")
        ev = load(folder / name / "validation.json")
        require(
            (r["steps"], r["seed"], r["updates"], r["validation_seed"], r["episodes"])
            == (8192, seed, 256, VALIDATION, 20),
            "Unequal pilot budget",
        )
        require(
            len(logs) == 8
            and all(log["minibatch_updates"] == 32 for log in logs)
            and ev["seed"] == VALIDATION
            and ev["episodes"] == 20
            and ev["global_step"] == 512000
            and ev["flag_rate"] == r["flag_rate"] == r["wins"] / 20
            and sum(ev["steps"]) + sum(ev["noop_steps"]) == r["validation_steps"],
            "Invalid report",
        )
        require(
            all(len(ev[k]) == 20 for k in ("steps", "noop_steps", "x_pos")),
            "Invalid evaluation",
        )
        first.append(logs[0])
        r["total_steps"] = r["steps"] + r["validation_steps"]
        for key in (
            "beta_mean",
            "beta_std",
            "entropy",
            "approx_kl",
            "clipfrac",
            "policy_loss",
            "value_loss",
        ):
            values = np.array([x[key] for x in logs])
            require(np.isfinite(values).all(), key)
            r[key] = float(values.mean())
    require(
        len({(a["obs"], a["actions"]) for a in first}) == 1,
        "Different starting rollouts",
    )
    require(first[1]["multiset"] == first[2]["multiset"], "Different beta multisets")
    require(first[1]["beta_std"] > 0, "Constant adaptive beta")
    require(
        all(
            0.003 - 1e-7 <= q <= 0.03 + 1e-7
            for row in first
            for q in row["beta_quantiles"]
        ),
        "Beta outside locked interval",
    )
    require(
        len(
            {
                tuple(load(folder / r["arm"] / "validation.json")["noop_steps"])
                for r in reports
            }
        )
        == 1,
        "Initial NOOP sequences differ",
    )
    return reports


def compare(folders, dest):
    rows = []
    for seed, folder in folders.items():
        rows += pilot(folder, seed)
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "pilot.csv", rows)
    diffs = []
    for seed in folders:
        arm = {r["arm"]: r for r in rows if r["seed"] == seed}
        for ctrl in ("fixed", "shuffled"):
            delta = arm["adaptive"]["wins"] - arm[ctrl]["wins"]
            diffs.append(
                {
                    "seed": seed,
                    "control": ctrl,
                    "extra_flags": delta,
                    "delta_pp": 5 * delta,
                }
            )
    write(dest / "paired.csv", diffs)
    summary = {"seeds": sorted(folders), "complete": set(folders) == set(SEEDS)}
    for ctrl in ("fixed", "shuffled"):
        d = np.array([r["delta_pp"] for r in diffs if r["control"] == ctrl])
        summary[ctrl] = {
            "mean_delta_pp": float(d.mean()),
            "paired_sd": float(d.std(ddof=1)) if len(d) > 1 else None,
            "better": int((d > 0).sum()),
            "equal": int((d == 0).sum()),
            "worse": int((d < 0).sum()),
        }
    summary["train_steps"] = sum(r["steps"] for r in rows)
    summary["validation_steps"] = sum(r["validation_steps"] for r in rows)
    summary["per_arm"] = {}
    for arm in ARMS:
        use = [r for r in rows if r["arm"] == arm]
        summary["per_arm"][arm] = {
            "mean_flag_rate": float(np.mean([r["flag_rate"] for r in use])),
            "sd_flag_rate": float(np.std([r["flag_rate"] for r in use], ddof=1))
            if len(use) > 1
            else None,
            "mean_beta": float(np.mean([r["beta_mean"] for r in use])),
            "validation_steps": sum(r["validation_steps"] for r in use),
            "train_steps": sum(r["steps"] for r in use),
            "elapsed_seconds": sum(r["train_s"] + r["eval_s"] for r in use),
        }
    (dest / "paired.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def check_resets(rows, dest):
    """Validate matched resets against the original nine validation logs."""
    require(
        [(r["train_seed"], r["arm"]) for r in rows]
        == [(s, arm) for s in SEEDS for arm in ARMS],
        "Missing paired arm",
    )
    out = []
    for r in rows:
        seed, arm, eps = r["train_seed"], r["arm"], r["episodes"]
        old = load(dest / "evidence" / str(seed) / arm / "validation.json")
        require(
            [e["seed"] for e in eps] == list(range(VALIDATION, VALIDATION + 20)),
            "Reset seed mismatch",
        )
        require([e["noop_steps"] for e in eps] == old["noop_steps"], "NOOP mismatch")
        require(
            all(type(e["flag"]) is bool and 0 <= e["steps"] <= 3000 for e in eps),
            "Invalid rollout",
        )
        require(
            all(eps[0][k] == old[k][0] for k in ("steps", "x_pos")),
            "First episode mismatch",
        )
        out.append(
            {
                "seed": seed,
                "arm": arm,
                "original_wins": round(old["flag_rate"] * 20),
                "reset_wins": sum(e["flag"] for e in eps),
                "validation_steps": sum(e["steps"] + e["noop_steps"] for e in eps),
            }
        )
    write(dest / "resets.csv", out)
    return out


def write_report(dest):
    """Write only completed arms. A partial result is never promoted to a win."""
    lines = ["# Kết quả thăm dò Wave 2", ""]
    if (dest / "paired.json").is_file():
        summary = load(dest / "paired.json")
        rows = read(dest / "pilot.csv")
        lines.extend(
            [
                "## 4-2 sau 8.192 bước bổ sung",
                "",
                (
                    f"Đã kiểm tra đủ ba cấu hình ở {len(summary['seeds'])}/3 seed train. "
                    "Mỗi ô là số lượt lấy cờ trên 20 lượt validation. Chênh lệch tính theo điểm phần trăm."
                ),
                "",
                "| Seed | β cố định | β(s) | β xáo | So với cố định | So với xáo |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for seed in summary["seeds"]:
            w = {r["arm"]: int(r["wins"]) for r in rows if int(r["seed"]) == seed}
            a = w["adaptive"]
            lines.append(
                f"| {seed} | {w['fixed']} | {a} | {w['shuffled']} | "
                f"{5 * (a - w['fixed']):+d} | {5 * (a - w['shuffled']):+d} |"
            )
        lines.extend(
            [
                "",
                "| Nhánh | Tỷ lệ cờ trung bình | Độ lệch chuẩn giữa seed | β trung bình | Bước train | Bước validation |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for key, title in [
            ("fixed", "Cố định"),
            ("adaptive", "Thích ứng"),
            ("shuffled", "Xáo"),
        ]:
            a = summary["per_arm"][key]
            sd = "—" if a["sd_flag_rate"] is None else f"{a['sd_flag_rate']:.1%}"
            lines.append(
                f"| {title} | {a['mean_flag_rate']:.1%} | {sd} | {a['mean_beta']:.6f} | "
                f"{a['train_steps']} | {a['validation_steps']} |"
            )
        lines.extend(
            [
                "",
                (
                    "Đã đối chiếu quan sát và hành động ở đợt đầu, phân bố β của hai nhánh có dự đoán "
                    "và thứ tự NOOP khi chấm. Ngân sách train và số lượt validation bằng nhau. "
                    "Chi phí validation tính cả NOOP, thay đổi theo thời lượng mỗi lượt. "
                    "Một lượt validation dùng lại seed 8102 không phải một seed train mới."
                ),
                "",
            ]
        )
        if summary["complete"]:
            for name, label in [("fixed", "β cố định"), ("shuffled", "β xáo")]:
                d = summary[name]
                lines.append(
                    f"- So với {label}, β(s) hơn ở {d['better']}/3 seed, bằng ở {d['equal']}/3, "
                    f"kém ở {d['worse']}/3. Chênh lệch trung bình {d['mean_delta_pp']:+.1f} điểm phần trăm."
                )
            lines += [
                "",
                (
                    "Ba seed và một checkpoint xuất phát chỉ cho bằng chứng thăm dò. "
                    "Chưa dùng seed chấm cuối, không dùng bảng này để thay checkpoint nộp."
                ),
                "",
            ]
    if (dest / "resets.csv").is_file():
        rows = read(dest / "resets.csv")
        lines += [
            "## Kiểm tra độ nhạy với cách lấy mẫu",
            "",
            (
                "Giữ lại 9 checkpoint và chuỗi NOOP. Đặt lại seed Torch bằng seed môi trường ở đầu từng lượt. "
                "Đây là phép kiểm tra bổ sung sau khi xem kết quả, tách khỏi bộ chấm gốc."
            ),
            "",
            "| Seed train | β cố định | β(s) | β xáo |",
            "|---|---:|---:|---:|",
        ]
        for seed in SEEDS:
            w = {r["arm"]: r["reset_wins"] for r in rows if int(r["seed"]) == seed}
            lines.append(
                f"| {seed} | {w['fixed']}/20 | {w['adaptive']}/20 | {w['shuffled']}/20 |"
            )
        totals = [
            sum(int(r["reset_wins"]) for r in rows if r["arm"] == arm) for arm in ARMS
        ]
        steps = sum(int(r["validation_steps"]) for r in rows)
        lines += [
            "| Tổng | " + " | ".join(f"{n}/60" for n in totals) + " |",
            "",
            f"Thêm {steps} bước validation tính cả NOOP. Không train thêm và không gộp hai cách chấm.",
            "",
        ]
    for name in ("A11", "A33"):
        if (dest / f"{name}.json").exists():
            s = load(dest / f"{name}.json")
            lines.extend(
                [
                    f"## {name} chưa gặp khi huấn luyện predictor",
                    "",
                    f"Có {s['positive']}/{s['n']} trạng thái quan trọng, từ {s['episodes']} lượt có dữ liệu.",
                    "",
                ]
            )
            if "score" in s:
                lines.extend(
                    [
                        (
                            f"AP của MLP là {s['score']:.3f}, điểm hằng {s['constant_ap']:.3f}, "
                            f"entropy cao {s['entropy']:.3f}, entropy thấp {s['low_entropy']:.3f}. "
                            f"Khoảng bootstrap 95% cho AP của MLP theo lượt gốc là "
                            f"{s['score_interval'][0]:.3f}–{s['score_interval'][1]:.3f}."
                        ),
                        "",
                        "Chênh lệch AP trên cùng mẫu bootstrap theo lượt gốc, với khoảng 95% trong ngoặc.",
                        "",
                    ]
                )
                for control, title in (
                    ("constant", "điểm hằng"),
                    ("low_entropy", "entropy thấp"),
                ):
                    diff = s["paired_ap"][control]
                    lo, hi = diff["interval"]
                    lines.append(
                        f"- MLP so với {title} đạt {diff['delta']:+.3f} ({lo:+.3f} đến {hi:+.3f})."
                    )
                lines.append("")
            else:
                lines.extend(["Không đủ cả hai lớp để so khả năng xếp hạng.", ""])
    if len(lines) > 2:
        (dest / "README.md").write_text(
            "\n".join(lines).rstrip() + "\n", encoding="utf-8"
        )


def external(folder, name, predictor):
    """Apply the frozen predictor to an entirely new checkpoint, no refit."""
    states = read(folder / "states.csv")
    rs = read(folder / "branches.csv")
    from scripts.hien_wave2_collect import plan

    expected = plan(name)
    require(
        load(folder / "plan.json")
        == {"rows": expected, "continuation": list(range(4601, 4611))},
        "Domain mismatch",
    )
    marks = {
        f"{name}-{row['prefix_seed']}-{i}": x
        for row in expected
        for i, x in enumerate(row["marks"], 1)
    }
    require(
        {s["state_id"]: float(s["target_x"]) for s in states} == marks,
        "Incorrect x or seed",
    )
    require(
        len(states) == 24 and all(r["checkpoint"] == name for r in states),
        "Unexpected states",
    )
    prior = {
        s["obs_hash"]
        for split in ("train", "validation")
        for s in read(ROOT.parent / "wave1" / split / "states.csv")
    }
    groups, bad = validate(rs, states)
    require(not bad, "Rejected rows")
    with np.load(folder / "features.npz", allow_pickle=False) as f:
        pred = portable_score(f["features"], predictor)
        scores = dict(zip(f["state_id"].tolist(), pred))
    require(
        set(scores) == {s["state_id"] for s in states if s["status"] == "ok"}
        and len(scores) == len(pred),
        "Features do not match",
    )
    result = []
    for s in states:
        if s["status"] != "ok" or s["obs_hash"] in prior:
            continue
        k = s["state_id"]
        g = groups[k]
        require(set(map(int, g)) == set(range(4601, 4611)), k)
        flags = np.array([g[i] for i in sorted(g)])
        p = np.array([float(s[f"p{i}"]) for i in range(7)])
        require(np.isclose(p.sum(), 1) and (p >= 0).all(), "Invalid policy")
        p /= p.sum()
        d, regret = plug_in(flags, p)
        result.append(
            {
                "state_id": k,
                "episode": s["episode"],
                "D": d,
                "D_cv": cv_gap(flags),
                "R": regret,
                "R_cv": cv_regret(flags, p),
                "policy_value": float(p @ flags.mean(0)),
                "label": int(d >= 0.5 - 1e-9),
                "score": float(scores[k]),
                "entropy": float(s["entropy"]),
            }
        )
    return result


def external_summary(rows):
    count = sum(r["label"] for r in rows)
    summary = {
        "n": len(rows),
        "positive": count,
        "episodes": len({r["episode"] for r in rows}),
    }
    if 0 < count < len(rows):
        summary["constant_ap"] = count / len(rows)
        for k, sign in (("score", 1), ("entropy", 1), ("entropy", -1)):

            def metric(sample, sign=sign, k=k):
                return average_precision(
                    [r["label"] for r in sample], [sign * r[k] for r in sample]
                )

            field = k if sign == 1 else "low_entropy"
            summary[field] = float(metric(rows))
            summary[field + "_interval"] = cluster_interval(rows, metric, 2000)
        summary["paired_ap"] = {}
        for control in ("constant", "low_entropy"):

            def difference(sample, control=control):
                labels = [r["label"] for r in sample]
                score = average_precision(labels, [r["score"] for r in sample])
                base = (
                    np.mean(labels)
                    if control == "constant"
                    else average_precision(labels, [-r["entropy"] for r in sample])
                )
                return score - base

            summary["paired_ap"][control] = {
                "delta": float(difference(rows)),
                "interval": cluster_interval(rows, difference, 2000),
            }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "inputs", type=Path, help="Folder containing 711, 712, 713, A11, A33"
    )
    parser.add_argument("--dest", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--weights", type=Path, default=Path("tmp/pdfs/wave2/predictor.npz")
    )
    args = parser.parse_args()
    folders = {
        s: args.inputs / str(s)
        for s in SEEDS
        if (args.inputs / str(s) / "summary.json").is_file()
    }
    if folders:
        print(compare(folders, args.dest))
        for seed, folder in folders.items():
            archive(
                folder,
                args.dest / "evidence" / str(seed),
                ["summary.json"]
                + [
                    f"{arm}/{key}"
                    for arm in ARMS
                    for key in ("updates.json", "progress.csv", "validation.json")
                ],
            )
    if (args.inputs / "paired_validation.json").is_file():
        require(len(folders) == len(SEEDS), "Missing validation reference")
        check_resets(load(args.inputs / "paired_validation.json"), args.dest)
        archive(args.inputs, args.dest / "evidence", ["paired_validation.json"])
    for name in ("A11", "A33"):
        folder = args.inputs / name
        if (folder / "branches.csv").is_file():
            args.dest.mkdir(exist_ok=True, parents=True)
            with np.load(args.weights, allow_pickle=False) as w:
                require(
                    str(w["model_sha256"])
                    == "15eec777c2d1477ed40c67f471dbc72951bee2dff39ceec2c753497ac08c7a7c",
                    "Unrecognized predictor",
                )
                rows = external(folder, name, dict(w))
            archive(
                folder,
                args.dest / "evidence" / name,
                ["plan.json", "features.npz", "states.csv", "branches.csv"],
            )
            write(args.dest / f"{name}.csv", rows)
            summary = external_summary(rows)
            (args.dest / f"{name}.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            print(name, summary)
    if args.dest.exists():
        write_report(args.dest)
        evidence = args.dest / "evidence"
        if evidence.is_dir():
            hashes = {
                p.relative_to(evidence).as_posix(): hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
                for p in sorted(evidence.rglob("*"))
                if p.is_file()
            }
            (args.dest / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
