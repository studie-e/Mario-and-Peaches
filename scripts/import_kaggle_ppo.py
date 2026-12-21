"""Kiểm tra một thư mục output Kaggle đã tải về và nhập nếu WSL chưa chạy lượt đó."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from omegaconf import OmegaConf
import torch

from scripts.ppo_review import check_logs
from scripts.ppo_suite import FINAL, digest, save
from scripts.prepare_kaggle_ppo import ROOT, build


def import_run(source, root=ROOT):
    meta = json.loads((source / "kaggle-run.json").read_text())
    name = meta["name"]
    bundle, _ = build(name, root)
    if meta["hashes"] != bundle["hashes"]:
        raise ValueError("Mã hoặc cấu hình Kaggle khác bản đã khóa")
    if any(meta["versions"].get(k) != v for k, v in bundle["packages"].items()):
        raise ValueError("Môi trường Kaggle khác phiên bản đã khóa")
    cfg = OmegaConf.load(root / "configs" / f"{name}.yaml")
    if (root / name).exists():
        raise FileExistsError(name)
    # Chỉ nhận log và checkpoint đã định trước, không thực thi mã trong output.
    files = ["config.yaml", "kaggle-run.json", "progress.csv", "episodes.csv",
             "evals.csv", "reward_stats.csv"]
    if cfg.level == "4-2":
        files.append("warp_steps.csv")
    with tempfile.TemporaryDirectory(dir=root, prefix="partial-import-") as tmp:
        run = Path(tmp) / name
        (run / "checkpoints").mkdir(parents=True)
        for file in files:
            shutil.copyfile(source / file, run / file)
        check_logs(run, cfg)
        for step in (503808, FINAL):
            rel = f"checkpoints/step_{step:09d}.pt"
            shutil.copyfile(source / rel, run / rel)
            ck = torch.load(run / rel, map_location="cpu", weights_only=True)
            if ck["global_step"] != step or ck["config"] != OmegaConf.to_container(cfg, resolve=True):
                raise ValueError(rel)
            if not ck["model"] or not all(torch.isfinite(t).all() for t in ck["model"].values()):
                raise ValueError("Tensor không hợp lệ")
            # Ghi lại từ dữ liệu đã đọc bằng weights_only trước khi chuyển cho bộ chấm gốc.
            if step == FINAL and digest(run / rel) != meta["sha256"]:
                raise ValueError("Sai hash checkpoint cuối")
            torch.save(ck, run / rel)
        save(run / "trained.json", dict(sha256=digest(run / rel), source="kaggle",
                                         original_sha256=meta["sha256"]))
        state = json.loads((root / "status.json").read_text())
        plan = json.loads((root / "protocol.json").read_text())
        if state.get("job") not in plan["jobs"] or plan["jobs"].index(name) <= plan["jobs"].index(state["job"]):
            raise RuntimeError("WSL đã tới lượt này, giữ riêng bản Kaggle")
        if (root / name).exists():
            raise FileExistsError(name)
        run.rename(root / name)
    print("Đã nhập", name, "để WSL chấm 3 seed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    import_run(parser.parse_args().source)
