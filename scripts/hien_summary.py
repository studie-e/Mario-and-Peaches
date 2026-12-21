"""Generate a local, shareable report from complete branch sets. No Torch dependency."""
import argparse
import csv
import json
import time
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("results/ppo-adaptive")
ACTIONS = ["Thả nút", "Phải", "Phải+A", "Phải+B", "Phải+A+B", "A", "Trái"]


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def group(rows):
    sets = defaultdict(dict)
    for row in rows:
        key = row["state_id"], row["continuation_seed"]
        a = int(row["action"])
        if a in sets[key] or int(row["valid"]) != 1 or row["flag"] not in ("0","1"):
            raise ValueError(f"Invalid or duplicate row {key} {a}")
        sets[key][a] = row
    selected = defaultdict(list)
    for (sid, seed), actions in sets.items():
        if set(actions)==set(range(7)):
            selected[sid].append((seed,[int(actions[i]["flag"]) for i in range(7)]))
    return selected


def render(root):
    lines = ["# Hiền · Đối chứng 4-2", "", "Cập nhật theo dữ liệu đã ghi lúc "+datetime.now().astimezone().isoformat(timespec="seconds"),
             "", "Từng ô hành động ghi số lượt lấy cờ khi ép nút đúng một quyết định rồi trả quyền cho mạng. "
             "Các cột trong một hàng dùng cùng bộ seed tiếp diễn. Chỉ tính bộ đủ bảy hành động. "
             "Mỗi trạng thái chỉ có tối đa năm lần thử mỗi nút. Số 0 chưa loại trừ khả năng thắng.", ""]
    files = []
    finished = True
    for name,title in (("demo","Ba tình huống đã biết"),("pilot","Mẫu thăm dò trên các lượt mới")):
        d=root/"hien-v2"/name
        lines += ["## "+title,""]
        if not (d/"branches.csv").exists():
            lines += ["Chưa có kết quả nhánh.", ""]
            finished = False
            continue
        rows=table(d/"branches.csv")
        states=table(d/"states.csv")
        lookup={s["state_id"]:s for s in states}
        if any(lookup[r["state_id"]]["obs_hash"]!=r["obs_hash"] for r in rows):
            raise ValueError("State hash mismatch")
        groups=group(rows)
        count=sum(map(len,groups.values()))
        finished &= count == len(states)*5
        lines += [f"Đã ghi {len(rows)}/{len(states)*35} nhánh, có {count} bộ hoàn chỉnh trên {len(states)} trạng thái.", ""]
        if name=="pilot":
            lines += ["Lấy lần đầu x đạt 1.900 và 2.400 từ B11, C11, C33, B22 với seed 6201–6203. "
                      "Chỉ lấy mốc thực sự tới được. Giữ riêng B22. Không gộp với demo để tính độ chính xác.", ""]
        else:
            lines += ["B11-01 ở bước 189, Chi-02 ở 248 và Chi-21 ở 242. Ba lượt gốc đã được phát lại độc lập. "
                      "Thắng sau khi đổi nút trong một lượt cũ không bảo đảm thắng khi đổi chuỗi lấy mẫu phía sau.", ""]
        lines += ["| Trạng thái | Seed | "+" | ".join(ACTIONS)+" | D | R |","|---|---|"+"---:|"*9]
        for sid, samples in sorted(groups.items()):
            n=len(samples)
            wins=[sum(x[1][a] for x in samples) for a in range(7)]
            D=(max(wins)-min(wins))/n
            R=(max(wins)-sum(float(lookup[sid][f"p{i}"])*v for i,v in enumerate(wins)))/n
            lines.append("| "+" | ".join([sid,", ".join(sorted(x[0] for x in samples)),
                        *[f"{v}/{n}" for v in wins],f"{D:.3f}",f"{R:.3f}"])+" |")
        lines += ["", "D là chênh lệch tỷ lệ thắng cao nhất và thấp nhất. R lấy mức cao nhất trừ trung bình theo xác suất của mạng. "
                  "Đây là ước lượng thăm dò trên cùng các lần lặp nên có thể lạc quan.", ""]
        if count == len(states)*5:
            files.extend(d/key for key in ("states.csv","controls.csv","features.npz","protocol.json","branches.csv","metrics.csv","status.json"))
    for section, title in (("reward39","Đối chứng phần thưởng ở đợt 39"),("entropy","Thử nghiệm bộ điều khiển entropy")):
        folder=root/section
        status=folder/"status.json"
        lines += ["## "+title,""]
        progress=json.loads(status.read_text()) if status.exists() else {}
        done = progress.get("stage") in ("complete","error")
        finished &= done
        if section=="reward39":
            lines += ["Hai lượt B phải trùng nhau trước khi thử giảm nửa và toàn bộ phần thưởng vượt trần. "
                      "Chỉ thay đổi đợt 39, so gradient sau cắt chuẩn và KL, không dùng kết quả ngắn để xếp hạng màn.", ""]
            path = folder/progress.get("tag","B")/"progress.csv"
            if path.exists() and not done:
                lines += [f"Lượt {progress.get('tag')}, đã ghi {len(table(path))} đợt cập nhật.", ""]
            cmp=folder/"comparison.json"
            if cmp.exists():
                lines += ["| Bản | Điểm bị chặn | KL đợt 39 | Lệch gradient L2 | Đợt đầu khác hành động |","|---|---:|---:|---:|---:|"]
                for key,r in json.loads(cmp.read_text()).items():
                    lines.append(f"| {key} | {r['withheld']:.3f} | {r['kl']:.6f} | {r.get('gradient_delta_l2','—')} | {r.get('first_different_action_rollout') or '—'} |")
                lines.append("")
        else:
            lines += ["UCB, β cố định, β ngẫu nhiên và PBT bốn thành viên dùng C11 tại 503.808 bước. "
                      "Mỗi đoạn đặt lại giả lập và chuẩn hóa, kế thừa Adam. Chỉ thử vận hành, validation ngắn và chi phí PBT cao hơn. "
                      "Không phải điểm chấm chính thức.", ""]
            path=folder/"scores.csv"
            if path.exists():
                scores=table(path)
                lines += [f"Đã ghi {len(scores)} lượt kiểm tra cấu hình.", ""]
                if done:
                    lines += ["| Vòng | Phương pháp | β | Tỷ lệ cờ validation |","|---:|---|---:|---:|"]
                    for x in scores:
                        lines += [f"| {int(x['round'])+1} | {x['method']} | {x['beta']} | {x['validation']} |"]
                    lines.append("")
        lines += ["Trạng thái lưu lần cuối `"+json.dumps(progress,ensure_ascii=False)+"`",""]
        if done:
            files.extend(x for x in folder.iterdir() if x.suffix in (".json",".csv"))
    lines += ["Thời điểm cập nhật phản ánh lần đọc tệp. Nếu máy hoặc WSL dừng, trạng thái đã lưu có thể cũ. "
              "Dữ liệu thô nằm trong thư mục con. Các gói ZIP chỉ đưa vào phần đã chạy xong, không chứa trọng số."]
    path=root/"REPORT.md"
    temp=path.with_suffix(".tmp")
    temp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    temp.replace(path)
    if files:
        bundle=root/"ban-giao.zip"
        tmp=bundle.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
            for p in [path,*files]:
                z.write(p,p.relative_to(root))
            for name in ("branch_42.py","reward_fork_42.py","entropy_lab.py","hien_summary.py"):
                z.write(Path("scripts")/name)
        tmp.replace(bundle)
    return finished


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours",type=float,default=0)
    args = parser.parse_args()
    until=time.monotonic()+3600*args.hours
    while True:
        try:
            if render(ROOT):
                break
        except (PermissionError, FileNotFoundError, json.JSONDecodeError) as exc:
            if not args.hours:
                raise
            print(exc,flush=True)
        if time.monotonic()>=until:
            break
        time.sleep(60)
