"""Đóng gói bài nộp nhom-<số>.zip theo Mục 7 của đề và Mục 3 của kế hoạch.

    python scripts/dong_goi.py 7            # tạo nhom-7.zip
    python scripts/dong_goi.py 7 --kiem-tra # chỉ kiểm tra, không nén

Mã nguồn lấy từ thư mục gốc repo; runs/, checkpoints/, danh-gia/, bao-cao.pdf, slide_final.pdf lấy từ nop-bai/.
"""
import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MA_NGUON = ["mario_ppo", "tests", "configs", "scripts", "notebooks", "pyproject.toml"]
NOP = Path("nop-bai") if Path("nop-bai").is_dir() else Path(".")
TAI_LIEU = ("bao-cao.pdf", "slide_final.pdf", "README.md", "code_commit.txt", "model_manifest.json")
LOG = ("config.yaml", "progress.csv", "evals.csv")
DU_LIEU = Path(__file__).with_name("submission_data.txt").read_text(encoding="utf-8").splitlines()
BO_QUA = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}


def kiem_tra():
    loi, canh_bao = [], []
    for f in [*MA_NGUON, *DU_LIEU]:
        if not Path(f).exists():
            loi.append(f"thiếu mã nguồn {f}")
    for f in TAI_LIEU:
        if not (NOP / f).is_file():
            loi.append(f"thiếu {NOP / f}")

    levels = sorted(p.stem for p in (NOP / "checkpoints").glob("*.pt"))
    if "1-1" not in levels:
        loi.append("thiếu nop-bai/checkpoints/1-1.pt")
    if len(levels) < 2:
        loi.append("thiếu checkpoint màn thưởng trong nop-bai/checkpoints/")
    for lv in levels:
        for f in (f"danh-gia/ket-qua-{lv}.json", f"danh-gia/{lv}.mp4"):
            if not (NOP / f).exists():
                loi.append(f"{lv}: thiếu nop-bai/{f}")
        run = NOP / "runs" / lv
        for f in LOG:
            if not (run / f).is_file():
                loi.append(f"{lv}: thiếu {run / f}")
        if any(run.glob("*/config.yaml")):
            loi.append(f"{lv}: chuyển cấu hình và log trực tiếp vào {run}")
    if len(levels) > 3:
        canh_bao.append(f"có {len(levels)} checkpoint ({', '.join(levels)}); kế hoạch chỉ nộp 1-1, màn thưởng, "
                        "và tối đa một màn ngoài danh sách")
    return levels, loi, canh_bao


def tep_ma_nguon():
    for f in [*MA_NGUON, *DU_LIEU]:
        p = Path(f)
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
        for x in files:
            if not BO_QUA.intersection(x.parts) and x.suffix != ".pyc":
                yield x, x.as_posix()


def tep_nop(levels):
    for name in TAI_LIEU:
        yield NOP / name, name
    for level in levels:
        for name in (f"checkpoints/{level}.pt", f"danh-gia/{level}.mp4", f"danh-gia/ket-qua-{level}.json"):
            yield NOP / name, name
        run = NOP / "runs" / level
        files = [run / name for name in LOG]
        files.append(run / "resume_history.json")
        files.extend(sorted((run / "source_segments").glob("*")))
        for path in files:
            if path.is_file():
                yield path, path.relative_to(NOP).as_posix()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("so_nhom")
    p.add_argument("--kiem-tra", action="store_true")
    args = p.parse_args(argv)

    levels, loi, canh_bao = kiem_tra()
    print(f"màn có checkpoint: {', '.join(levels) or '(chưa có)'}")
    for m in canh_bao:
        print("CẢNH BÁO:", m)
    for m in loi:
        print("LỖI:", m)
    if loi:
        raise SystemExit("chưa đủ điều kiện nộp, sửa các lỗi trên rồi chạy lại")

    if args.kiem_tra:
        return

    out = Path(f"nhom-{args.so_nhom}.zip")
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        archive = Path(staging) / out.name
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for src, arc in [*tep_ma_nguon(), *tep_nop(levels)]:
                z.write(src, arc)
        archive.replace(out)
    print(f"đã tạo {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
