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
             "Ở demo và pilot, mỗi trạng thái có tối đa năm lần thử mỗi nút. Số 0 chưa loại trừ khả năng thắng.", ""]
    files = []
    wave = root/"hien-v2"/"wave1"
    if (wave/"split_summary.csv").exists():
        info = json.loads((wave/"counts.json").read_text())
        stats = {s["split"]: s for s in table(wave/"split_summary.csv")}
        lines += ["## Dữ liệu giao Linh và Cúc", "",
                  "Đã thu 100 lượt gốc theo [giao thức V2](../ppo-validation/PROTOCOL_SUPPLEMENT.md). "
                  "Nhãn chính là D ≥ 0,5. Pilot và các bản Kaggle chạy lặp test được giữ riêng.", "",
                  "| Tập | Lượt có dữ liệu / đã chạy | Trạng thái | Nhánh đã ghi | Quan trọng | Còn lại |",
                  "|---|---:|---:|---:|---:|---:|"]
        for split, row in info.items():
            s = stats.get(split, {})
            lines.append(f"| {split} | {row['kept_episodes']}/{row['episodes']} | {row['kept']} | "
                         f"{row['branches']} | {s.get('important','giữ kín')} | {s.get('other','giữ kín')} |")
        lines += ["", "Xem [dữ liệu và hướng dẫn bàn giao](hien-v2/wave1/README.md). "
                  "Linh chỉ dùng train để khớp bộ chuẩn hóa, dùng validation để chọn mô hình. "
                  "Cúc giữ nhãn test đến khi đã nhận dự đoán đóng băng.", ""]
    audit = root/"reward61"/"audit.json"
    if audit.exists():
        data = json.loads(audit.read_text())
        lines += ["## Khi giảm 3,77 điểm, hành động thay đổi từ lúc nào?", "",
                  "Seed 22, màn 4-2, bốn lượt chạy lại từ cùng checkpoint. Trong 60 đợt đầu, hành động và trọng số "
                  "khớp theo mã băm. Ở đợt 61, cả bốn bản vẫn nhận cùng ảnh và chọn cùng hành động. "
                  "Chỉ trong đợt này, nhóm giảm phần thưởng tiến xa hơn x = 3.161. "
                  "Từ đợt 62, tất cả lại dùng chung luật thưởng.", "",
                  "| Phiên bản | Điểm giảm | Lệch gradient L2 | Cosine với B | KL đợt 61 | Đợt đầu khác hành động |",
                  "|---|---:|---:|---:|---:|---:|"]
        for key, name in (("B","Gốc"), ("B-repeat","Lặp gốc"), ("half","Giảm nửa"), ("cap","Bỏ phần vượt trần")):
            r = data[key]
            lines.append(f"| {name} | {r['withheld']:.3f} | {r['gradient_delta_l2']:.6f} | "
                         f"{r['gradient_cosine']:.6f} | {r['kl']:.6f} | {r['first_change_actions'] or 'Không khác'} |")
        lines += ["", "Hai đối chứng khớp cả 62 đợt. Hai mức giảm đều làm thay đổi lợi thế GAE và trọng số ở đợt 61, "
                  "rồi làm chuỗi hành động khác ở đợt 62. Bỏ toàn bộ phần vượt trần làm độ lệch gradient của minibatch "
                  "đầu gần gấp đôi so với giảm nửa, nhưng KL của cả đợt lại nhỏ hơn. "
                  "Vì vậy chỉ nhìn KL có thể bỏ sót thay đổi trong cách chọn hành động.", "",
                  "3,77 điểm chỉ bằng khoảng 0,265% tổng thưởng thô 1.421,74 ở đợt 61. "
                  "Kết quả cho biết thời điểm phân kỳ trong một seed. Chưa thể kết luận tỷ lệ thắng về cuối tăng hay giảm. "
                  "Đã tính lại tích vô hướng và chuẩn từ gradient lưu bằng float64 vì cosine gốc vượt 1 do sai số số học. "
                  "Xem [kết quả kiểm tra](reward61/audit.json) và [bản gốc](reward61/comparison.json).", ""]
        files.extend(sorted(audit.parent.rglob("*.json")))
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
            if progress.get("remote_stage") == "error" and progress.get("remote_version") == 2:
                lines += [
                    f"**Seed 11 chưa tái lập được.** [Kaggle v2]({progress['remote_kernel']}) đã dừng ngay đợt đầu. "
                    "Cả 4.096 hành động khớp với WSL nhưng trọng số sau cập nhật khác nhau. "
                    "Ở độ chính xác 5 chữ số thập phân, policy loss là −0,01144 trên Kaggle và −0,01143 trên WSL. "
                    "Chưa thể suy ra tác động ở đợt 39 từ lần chạy này.", "",
                    f"**Kiểm chứng riêng với seed 22.** [Phiên Kaggle]({progress['independent_replay']}) dùng lịch sử "
                    "B22 và C22. Hai bản có 60 đợt đầu trùng thống kê thưởng. C22 bị giữ lại 3,77 điểm ở đợt 61. "
                    "Kết quả seed 22 được báo riêng vì không thay thế phép tái lập seed 11.", ""]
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
