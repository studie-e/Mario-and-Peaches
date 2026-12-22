"""Bayesian Optimization so với random search cho lr và β trên màn 4-2, rồi chấm cuối trên seed mới.

    python -m scripts.ppo_validation.bayesian_search --stage init            # 5 điểm khởi đầu dùng chung
    python -m scripts.ppo_validation.bayesian_search --stage init --only 0 1 # chia init hoặc random cho nhiều phiên
    python -m scripts.ppo_validation.bayesian_search --stage random          # 5 điểm ngẫu nhiên, chạy song song với init được
    python -m scripts.ppo_validation.bayesian_search --stage bayes           # 5 điểm do Gaussian Process đề xuất, cần xong init
    python -m scripts.ppo_validation.bayesian_search --stage final --final-seed 201 --arms baseline random  # chạy được khi bayes còn tìm
    python -m scripts.ppo_validation.bayesian_search --stage final --final-seed 201   # cần xong cả hai nhánh
    python -m scripts.ppo_validation.bayesian_search --stage flag            # tùy chọn: thưởng cờ 5 và 30
    python -m scripts.ppo_validation.bayesian_search --stage report

Mỗi lượt train nằm trong thư mục riêng và chỉ tính là xong khi có `trial.json`. Lượt dở dang được chạy
lại từ đầu, không nối lịch lr. Mọi số lấy từ `protocol.json` đã khóa.
"""
import argparse
import csv
from itertools import product
import json
from math import erf, exp, log, pi, sqrt
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.ppo_validation.experiment_protocol import ROOT, digest, load, verify_code

LR, BETA = "algo.lr", "algo.ent_coef"
SMOKE_STEPS = 1024


# ---- không gian và mô hình thay thế ----------------------------------------------------------------

def to_config(u, space):
    """[0,1]^2 -> {lr, β} theo thang log."""
    return {k: float(f"{exp(log(space[k][0]) + float(v) * log(space[k][1] / space[k][0])):.4g}")
            for k, v in zip((LR, BETA), u)}


def to_unit(cfg, space):
    return [log(cfg[k] / space[k][0]) / log(space[k][1] / space[k][0]) for k in (LR, BETA)]


def initial_configs(plan):
    """Mốc B11 và bốn điểm, mỗi điểm ở một góc phần tư của miền log."""
    rng = np.random.default_rng([plan["random_seed"], 0])
    corners = [(a, b) for a in (0, 1) for b in (0, 1)]
    return [dict(plan["baseline"])] + [to_config((np.array(c) + rng.uniform(.2, .8, 2)) / 2, plan["space"])
                                       for c in corners]


def random_configs(plan):
    rng = np.random.default_rng([plan["random_seed"], 1])
    return [to_config(rng.random(2), plan["space"]) for _ in range(plan["n_adaptive"])]


def matern52(a, b, length):
    r = np.sqrt((((a[:, None] - b[None]) / length) ** 2).sum(-1) * 5)
    return (1 + r + r * r / 3) * np.exp(-r)


def fit_gp(x, y):
    """Chọn siêu tham số GP bằng hợp lý biên trên lưới cố định, nên kết quả tái lập được."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mean = y.mean()
    best = None
    for l1, l2, signal, noise in product((.15, .3, .6, 1.2), (.15, .3, .6, 1.2), (.1, .2, .4), (.05, .1, .2, .3)):
        k = signal ** 2 * matern52(x, x, np.array([l1, l2])) + noise ** 2 * np.eye(len(x))
        chol = np.linalg.cholesky(k)
        z = np.linalg.solve(chol, y - mean)
        score = -.5 * z @ z - np.log(np.diag(chol)).sum()
        if best is None or score > best[0] + 1e-12:
            best = score, np.array([l1, l2]), signal, noise, chol
    _, length, signal, noise, chol = best
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y - mean))

    def predict(points):
        cross = signal ** 2 * matern52(np.asarray(points, float), x, length)
        v = np.linalg.solve(chol, cross.T)
        return mean + cross @ alpha, np.sqrt(np.maximum(signal ** 2 - (v * v).sum(0), 1e-12))
    predict.hyper = dict(length_lr=float(length[0]), length_beta=float(length[1]), signal=signal, noise=noise)
    return predict


def expected_improvement(mean, sd, best):
    z = (mean - best) / sd
    cdf = .5 * (1 + np.array([erf(v / sqrt(2)) for v in z]))
    return (mean - best) * cdf + sd * np.exp(-z * z / 2) / sqrt(2 * pi)


def propose(trials, plan):
    x = [to_unit(t["config"], plan["space"]) for t in trials]
    gp = fit_gp(x, [t["objective"] for t in trials])
    grid = np.array(list(product(np.linspace(0, 1, 41), repeat=2)))
    ei = expected_improvement(*gp(grid), gp(x)[0].max())
    i = int(ei.argmax())
    return to_config(grid[i], plan["space"]), dict(expected_improvement=float(ei[i]), **gp.hyper)


def recommend(trials, plan):
    """Cùng quy tắc cho hai nhánh: điểm đã thử có trung bình hậu nghiệm lớn nhất."""
    x = [to_unit(t["config"], plan["space"]) for t in trials]
    mean = fit_gp(x, [t["objective"] for t in trials])(x)[0]
    i = int(mean.argmax())
    return dict(trial=trials[i]["name"], config=trials[i]["config"], observed=trials[i]["objective"],
                posterior_mean=float(mean[i]))


# ---- chạy một lượt -----------------------------------------------------------------------------------

def rows_of(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_commands(commands):
    """Chạy đồng thời các cặp (tham số, tệp log), chờ hết rồi mới báo lỗi."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=os.getcwd())
    running = []
    for args, log_path in commands:
        with log_path.open("a") as stream:
            running.append((args, log_path, subprocess.Popen([sys.executable, "-u", *map(str, args)], stdout=stream,
                                                             stderr=subprocess.STDOUT, env=env)))
    failed = [(args, path, code) for args, path, process in running if (code := process.wait())]
    for args, path, code in failed:
        tail = "\n".join(path.read_text(errors="replace").splitlines()[-25:])
        raise RuntimeError(f"Lệnh lỗi {code}: {args}\n{tail}")


def start_checkpoint(root, plan):
    """Trọng số 1-4 đã nộp, bước về 0, Adam mới. Giống đợt 17 mô hình."""
    source = Path(plan["search"]["source_checkpoint"])
    if digest(source) != plan["source_sha256"]:
        raise ValueError("Sai SHA-256 checkpoint nguồn")
    target = root / "start.pt"
    if not target.exists():
        run_commands([(["-m", "scripts.chuyen_giao", source, target], root / "start.log")])
    return target


def summarise_train(run):
    progress, episodes = rows_of(run / "progress.csv"), rows_of(run / "episodes.csv")
    warp, last = rows_of(run / "warp_steps.csv"), progress[-1]
    kl = [float(r["approx_kl"]) for r in progress]
    n = max(1, len(episodes))
    return dict(train_steps=int(last["global_step"]), sps=float(last["sps"]), lr_first=float(progress[0]["lr"]),
                lr_last=float(last["lr"]), kl_mean=float(np.mean(kl)), kl_max=max(kl),
                clipfrac_mean=float(np.mean([float(r["clipfrac"]) for r in progress])),
                entropy_first=float(progress[0]["entropy"]), entropy_last=float(last["entropy"]),
                value_loss_last=float(last["value_loss"]), train_flag_rate_last100=float(last["flag_rate"]),
                stall_rate=sum(r["reason"] == "no_progress" for r in episodes) / n,
                warp_step_rate=sum(int(r["warp_steps"]) for r in warp) / max(1, sum(int(r["steps"]) for r in warp)))


def run_trial(root, name, config, train_seed, steps, eval_seeds, episodes, plan, meta):
    smoke = steps == SMOKE_STEPS
    run = root / "trials" / name
    done = run / "trial.json"
    expected = dict(config=config, train_seed=train_seed, requested_steps=steps, eval_seeds=list(eval_seeds))
    if done.exists():
        trial = json.loads(done.read_text(encoding="utf-8"))
        if any(trial[k] != v for k, v in expected.items()):
            raise ValueError(f"{name} đã chạy với cấu hình khác")
        print("Bỏ qua, đã xong:", name, flush=True)
        return trial
    if run.exists():
        kept = root / "partial" / f"{name}-{time.time_ns()}"
        kept.parent.mkdir(parents=True, exist_ok=True)
        run.rename(kept)
        print("Lượt dở dang được giữ tại", kept, flush=True)
    run.mkdir(parents=True)
    print(f"[{time.strftime('%H:%M:%S')}] {name} seed {train_seed} {config} {steps} bước", flush=True)
    started = time.time()
    run_commands([(["-m", "mario_ppo.train", "--config", plan["search"]["base_config"], f"seed={train_seed}",
                 f"run_dir={run}", f"resume={start_checkpoint(root, plan)}", f"algo.total_steps={steps}",
                 f"checkpoint_every={steps}", "eval_episodes=0", "video=false", "device=cpu",
                 *(["algo.num_steps=64"] if smoke else []), *[f"{k}={v}" for k, v in config.items()]],
                run / "train.log")])
    train_seconds = time.time() - started
    checkpoints = sorted((run / "checkpoints").glob("step_*.pt"))
    if len(checkpoints) != 1:
        raise ValueError(f"{name}: cần đúng một checkpoint cuối, thấy {len(checkpoints)}")
    # Mỗi seed chấm là một tiến trình riêng nên chạy đồng thời không đổi kết quả.
    outputs = {seed: run / f"eval-{seed}.json" for seed in eval_seeds}
    run_commands([(["-m", "mario_ppo.evaluate", "--ckpt", checkpoints[0], "--level", plan["level"], "--episodes",
                    episodes, "--seed", seed, "--out", out, *(["--max-steps", 100] if smoke else [])], run / f"eval-{seed}.log") for seed, out in outputs.items()])
    evals, eval_steps = [], 0
    for seed, out in outputs.items():
        data = json.loads(out.read_text())
        wins = round(data["flag_rate"] * episodes)
        evals.append(dict(seed=seed, wins=wins, episodes=episodes, mean_x=data["mean_x_pos"]))
        eval_steps += sum(data["steps"]) + sum(data["noop_steps"])
    trial = dict(meta, name=name, **expected, objective=sum(e["wins"] for e in evals) / (episodes * len(evals)),
                 evals=evals, eval_steps=eval_steps, **summarise_train(run), checkpoint_sha256=digest(checkpoints[0]),
                 train_seconds=round(train_seconds, 1), seconds=round(time.time() - started, 1),
                 cpu_count=os.cpu_count())
    write_json(done, trial)
    print(f"    {sum(e['wins'] for e in evals)}/{episodes * len(evals)} cờ, {trial['sps']} bước/giây, "
          f"{trial['seconds'] / 3600:.2f} giờ", flush=True)
    return trial


# ---- các giai đoạn -----------------------------------------------------------------------------------

def finished(root, stage):
    trials = [json.loads(p.read_text(encoding="utf-8")) for p in (root / "trials").glob(f"{stage}-*/trial.json")]
    return sorted(trials, key=lambda t: t["name"])


class Clock:
    """Không bắt đầu lượt mới nếu dự kiến vượt giờ của phiên Kaggle."""

    def __init__(self, hours, default_sps=75):
        self.start, self.limit, self.sps = time.time(), hours * 3600, default_sps

    def allows(self, steps):
        need = steps / self.sps * 1.05 + 900
        left = self.limit - (time.time() - self.start)
        if need > left:
            print(f"Dừng: cần khoảng {need / 3600:.1f} giờ, phiên còn {left / 3600:.1f} giờ. "
                  "Mở phiên mới với output này để chạy tiếp.", flush=True)
        return need <= left

    def learn(self, trial):
        self.sps = min(trial["sps"], self.sps * 1.5)


def search_stage(root, stage, plan, clock, steps, episodes, only=None):
    s = plan["search"]
    offset = 0 if stage == "init" else s["n_init"]
    count = s["n_init"] if stage == "init" else s["n_adaptive"]
    fixed = {"init": initial_configs, "random": random_configs}.get(stage)
    if only and (stage == "bayes" or not set(only) <= set(range(count))):
        raise ValueError("Chỉ chia được lượt init hoặc random. Lượt bayes phải chạy lần lượt")
    for j in only or range(count):
        name, meta = f"{stage}-{j}", dict(stage=stage, index=j)
        if (root / "trials" / name / "trial.json").exists():
            print("Bỏ qua, đã xong:", name, flush=True)
            continue
        if fixed:
            config = fixed(s)[j]
        else:
            before = finished(root, "init")
            if len(before) != s["n_init"]:
                raise ValueError(f"Nhánh bayes cần đủ {s['n_init']} lượt init, mới có {len(before)}")
            earlier = [t for t in finished(root, "bayes") if t["index"] < j]
            if len(earlier) != j:
                raise ValueError("Thiếu lượt bayes trước đó")
            config, meta["proposal"] = propose(before + earlier, s)
        if not clock.allows(steps):
            return False
        clock.learn(run_trial(root, name, config, s["train_seeds"][offset + j], steps, s["validation"]["seeds"],
                              episodes, plan, meta))
    return True


def flag_stage(root, plan, clock, steps, episodes):
    check = plan["search"]["flag_bonus_check"]
    for value in check["values"]:
        if not (root / "trials" / f"flag-{value}" / "trial.json").exists() and not clock.allows(steps):
            return False
        config = dict(plan["search"]["baseline"], **{"env.shaping_flag_bonus": value})
        clock.learn(run_trial(root, f"flag-{value}", config, check["train_seed"], steps,
                              plan["search"]["validation"]["seeds"], episodes, plan, dict(stage="flag", index=value)))
    return True


NEEDS = {"baseline": (), "random": ("init", "random"), "bayes": ("init", "bayes")}


def choose(root, plan, arms=None):
    """Khóa cấu hình cho vòng cuối, trước khi mở seed chấm cuối của nhánh đó.

    Mỗi nhánh chỉ cần các lượt của chính nó: baseline cố định, random cần init và random, bayes cần init và bayes.
    Vì vậy baseline và random chạy chấm cuối được trong lúc bayes còn tìm. Nhánh đã khóa thì không đổi.
    """
    s, path = plan["search"], root / "chosen.json"
    arms = [a for a in plan["final_eval"]["arms"] if a in (arms or plan["final_eval"]["arms"])]
    done = {k: finished(root, k) for k in ("init", "bayes", "random")}
    full = {"init": s["n_init"], "bayes": s["n_adaptive"], "random": s["n_adaptive"]}
    short = sorted({k for a in arms for k in NEEDS[a] if len(done[k]) != full[k]})
    if short:
        raise ValueError("Chưa đủ lượt tìm: " + ", ".join(f"{k} {len(done[k])}/{full[k]}" for k in short))
    make = {"baseline": lambda: dict(config=dict(s["baseline"])),
            "random": lambda: recommend(done["init"] + done["random"], s),
            "bayes": lambda: recommend(done["init"] + done["bayes"], s)}
    chosen = {a: make[a]() for a in arms}
    locked = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    # Chỉ so cấu hình. Trung bình hậu nghiệm có thể lệch ở chữ số cuối giữa hai máy.
    if any(a in locked and locked[a]["config"] != c["config"] for a, c in chosen.items()):
        raise ValueError("chosen.json khác kết quả tìm kiếm")
    if set(chosen) - set(locked):
        write_json(path, {a: locked.get(a, chosen.get(a)) for a in plan["final_eval"]["arms"]
                          if a in locked or a in chosen})
    return {a: locked.get(a, c) for a, c in chosen.items()}


def final_stage(root, plan, clock, train_seed, steps, episodes, arms=None):
    f = plan["final_eval"]
    if train_seed not in f["train_seeds"]:
        raise ValueError(f"Seed train cuối phải thuộc {f['train_seeds']}")
    chosen = choose(root, plan, arms)
    ran = {}
    # Nhánh chạy ở phiên trước vẫn được dùng lại khi nhánh sau chọn cùng cấu hình, bất kể thứ tự nhánh.
    for arm in f["arms"]:
        done = root / "trials" / f"final-{arm}-s{train_seed}" / "trial.json"
        if done.exists():
            trial = json.loads(done.read_text(encoding="utf-8"))
            if "reused_from" not in trial:
                ran.setdefault(json.dumps(trial["config"], sort_keys=True), trial)
    for arm, item in chosen.items():
        key = json.dumps(item["config"], sort_keys=True)
        name = f"final-{arm}-s{train_seed}"
        done = (root / "trials" / name / "trial.json").exists()
        if key in ran and not done:
            # Hai nhánh chọn cùng cấu hình thì cùng một bản train, không tốn thêm bước.
            target = root / "trials" / name
            target.mkdir(parents=True, exist_ok=True)
            write_json(target / "trial.json", dict(ran[key], name=name, arm=arm, reused_from=ran[key]["name"]))
            continue
        if not done and not clock.allows(steps):
            return False
        # Lượt đã xong: run_trial chỉ kiểm cấu hình rồi trả lại kết quả cũ.
        trial = run_trial(root, name, item["config"], train_seed, steps, f["eval_seeds"], episodes, plan,
                          dict(stage="final", index=train_seed, arm=arm))
        ran.setdefault(key, trial)
        clock.learn(trial)
    return True


# ---- báo cáo -----------------------------------------------------------------------------------------

def report(root, plan):
    s = plan["search"]
    init, bayes, rand, flag = (finished(root, k) for k in ("init", "bayes", "random", "flag"))
    final = finished(root, "final")
    columns = ["name", "stage", "train_seed", LR, BETA, "env.shaping_flag_bonus", "wins", "episodes", "objective",
               "train_steps", "eval_steps", "seconds", "sps", "lr_first", "lr_last", "kl_mean", "kl_max",
               "clipfrac_mean", "entropy_first", "entropy_last", "value_loss_last", "stall_rate", "warp_step_rate",
               "reused_from"]
    with (root / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for t in init + bayes + rand + flag + final:
            writer.writerow(dict(t, **t["config"], wins=sum(e["wins"] for e in t["evals"]),
                                 episodes=sum(e["episodes"] for e in t["evals"])))
    lines = ["# Bayesian Optimization và random search trên 4-2", ""]
    lines += [f"Mục tiêu: {s['objective']}", ""]
    if init or rand:
        lines += ["| Lượt | seed train | lr | β | Cờ | Bước train | Bước validation | Giờ | KL TB | Entropy cuối | Kẹt |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for t in init + bayes + rand + flag:
            wins, n = sum(e["wins"] for e in t["evals"]), sum(e["episodes"] for e in t["evals"])
            lines.append(f"| {t['name']} | {t['train_seed']} | {t['config'][LR]:g} | {t['config'][BETA]:g} | {wins}/{n} "
                         f"| {t['train_steps']:,} | {t['eval_steps']:,} | {t['seconds'] / 3600:.2f} | {t['kl_mean']:.4f} "
                         f"| {t['entropy_last']:.3f} | {t['stall_rate']:.1%} |")
        lines.append("")
    complete = (len(init), len(bayes), len(rand)) == (s["n_init"], s["n_adaptive"], s["n_adaptive"])
    if complete:
        chosen = choose(root, plan)
        lines += ["| Nhánh | Tốt nhất quan sát | Chọn | lr | β | Tổng bước train | Tổng bước validation | Giờ máy |",
                  "|---|---:|---|---:|---:|---:|---:|---:|"]
        for arm, trials in (("bayes", init + bayes), ("random", init + rand)):
            c = chosen[arm]
            lines.append(f"| {arm} | {max(t['objective'] for t in trials):.3f} | {c['trial']} | {c['config'][LR]:g} "
                         f"| {c['config'][BETA]:g} | {sum(t['train_steps'] for t in trials):,} "
                         f"| {sum(t['eval_steps'] for t in trials):,} | {sum(t['seconds'] for t in trials) / 3600:.1f} |")
        lines += ["", "Hai nhánh dùng chung lượt init, nên chi phí init có trong cả hai dòng. "
                  "Điểm validation cao nhất bị chọn nên thiên cao. So sánh thật nằm ở bảng chấm cuối.", ""]
    else:
        lines += [f"**Chưa đủ lượt tìm.** init {len(init)}/{s['n_init']}, bayes {len(bayes)}/{s['n_adaptive']}, "
                  f"random {len(rand)}/{s['n_adaptive']}.", ""]
    if final:
        arms, seeds = plan["final_eval"]["arms"], plan["final_eval"]["train_seeds"]
        table = {(t["arm"], t["train_seed"]): t for t in final}
        lines += ["## Chấm cuối trên seed mới", "", "Mỗi ô là số cờ theo từng seed chấm, mỗi seed 20 lượt.", "",
                  "| Nhánh | " + " | ".join(f"train {x}" for x in seeds) + " | Tổng |", "|---|" + "---|" * (len(seeds) + 1)]
        for arm in arms:
            cells, wins, n = [], 0, 0
            for x in seeds:
                t = table.get((arm, x))
                cells.append(" / ".join(str(e["wins"]) for e in t["evals"]) if t else "chưa chạy")
                if t:
                    wins, n = wins + sum(e["wins"] for e in t["evals"]), n + sum(e["episodes"] for e in t["evals"])
            lines.append(f"| {arm} | " + " | ".join(cells) + f" | {wins}/{n} |")
        lines += ["", "| Chênh lệch số cờ, cùng seed train | " + " | ".join(str(x) for x in seeds) + " |",
                  "|---|" + "---:|" * len(seeds)]
        for a, b in (("bayes", "baseline"), ("random", "baseline"), ("bayes", "random")):
            cells = []
            for x in seeds:
                pair = table.get((a, x)), table.get((b, x))
                cells.append(f"{sum(e['wins'] for e in pair[0]['evals']) - sum(e['wins'] for e in pair[1]['evals']):+d}"
                             if all(pair) else "-")
            lines.append(f"| {a} trừ {b} | " + " | ".join(cells) + " |")
        lines += ["", plan["final_eval"]["comparison"], ""]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["init", "random", "bayes", "flag", "final", "report"], required=True)
    parser.add_argument("--root", type=Path, default=ROOT / "bayes", help="nơi ghi các lượt chạy")
    parser.add_argument("--protocol", type=Path, default=ROOT, help="thư mục chứa protocol.json")
    parser.add_argument("--final-seed", type=int)
    parser.add_argument("--only", type=int, nargs="+", help="chỉ chạy các lượt này của init hoặc random")
    parser.add_argument("--arms", nargs="+", choices=["baseline", "random", "bayes"],
                        help="chấm cuối chỉ các nhánh này, ví dụ baseline random trong lúc bayes còn tìm")
    parser.add_argument("--hours", type=float, default=11.5)
    parser.add_argument("--smoke", action="store_true", help="chạy thử 1.024 bước, 1 lượt chấm, tự chạy các giai đoạn cần trước")
    args = parser.parse_args()
    plan = load(args.protocol)
    verify_code(plan)
    root = args.root.resolve()
    if args.smoke:
        root = root.with_name(root.name + "-smoke")
    root.mkdir(parents=True, exist_ok=True)
    clock = Clock(args.hours)
    search, final = plan["search"], plan["final_eval"]
    steps, final_steps = (SMOKE_STEPS,) * 2 if args.smoke else (search["trial_steps"], final["train_steps"])
    episodes, final_episodes = (1, 1) if args.smoke else (search["validation"]["episodes"], final["episodes"])
    before = {"bayes": ["init"], "final": ["init", "random", "bayes"]}.get(args.stage, []) if args.smoke else []
    for stage in [*before, args.stage]:
        if stage in ("init", "random", "bayes"):
            search_stage(root, stage, plan, clock, steps, episodes, args.only if stage == args.stage else None)
        elif stage == "flag":
            flag_stage(root, plan, clock, steps, episodes)
        elif stage == "final":
            final_stage(root, plan, clock, args.final_seed, final_steps, final_episodes, args.arms)
    report(root, plan)


if __name__ == "__main__":
    main()
