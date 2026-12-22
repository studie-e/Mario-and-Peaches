"""Sinh các notebook Kaggle chạy song song. Từ gốc repo: python -m scripts.ppo_validation.build_kaggle_notebook

Notebook tự ghi lại mã trong thư mục này và giao thức đã khóa, nên chạy được khi nhánh chưa push.
Sửa mã thì chạy lại lệnh trên.
"""
import json
from pathlib import Path

DATA = "results/ppo-validation"
OUT = Path("notebooks/ppo_validation")
COMMIT = "2a6fb0675cccae930b63f2d4b83f4d4105eae758"
PROTOCOL = ["scripts/ppo_validation/experiment_protocol.py", f"{DATA}/protocol.json"]
SEARCH_FILES = [*PROTOCOL, "scripts/ppo_validation/bayesian_search.py"]
BRANCH_FILES = [*PROTOCOL, f"{DATA}/protocol_supplement.json", "results/ppo-adaptive/cuc/predictor-splits-v1.csv", "scripts/ppo_validation/train_test_sampling.py",
                "scripts/ppo_validation/seven_action_branches.py", "scripts/ppo_validation/decision_metrics.py"]
HOLDOUT_FILES = [*PROTOCOL, f"{DATA}/round3_holdout.json", "results/ppo-adaptive/chi-verify-20261222/official-protocol.json",
                 "scripts/ppo_validation/bayesian_search.py", "scripts/ppo_validation/decision_metrics.py",
                 "scripts/ppo_validation/evaluate_checkpoints.py"]
HOLDOUT2_FILES = [*PROTOCOL, f"{DATA}/holdout2/protocol.json", f"{DATA}/holdout2/episodes.csv",
                  "scripts/ppo_validation/holdout2.py", "scripts/ppo_validation/seven_action_branches.py",
                  "scripts/ppo_validation/train_test_sampling.py", "scripts/ppo_validation/decision_metrics.py"]
SEARCH_PATHS = ["/best_models/1-4/selected-20261204/", "/results/ppo-team-20261220/configs/"]
BRANCH_PATHS = ["/runs/4-2/chi/", *[f"/results/ppo-team-20261220/4-2-{a}/checkpoints/" for a in ("B-s11", "C-s11", "C-s33", "B-s33")],
                "/best_models/1-4/selected-20261204/"]

SETUP = """**Cài đặt.** Accelerator = `None`, Internet = `On`. Repo riêng tư thì thêm secret `GITHUB_TOKEN` (quyền đọc) trong
Add-ons → Secrets. Sau đó **Save Version → Save & Run All**. Không cần sửa ô nào.

Seed, miền tham số và ngân sách nằm trong `protocol.json` đã khóa. Mã báo lỗi nếu lệch."""

CLONE = '''import os, subprocess

COMMIT   = "@COMMIT@"
REPO     = "github.com/studie-e/Mario-and-Peaches"
REPO_DIR = "/tmp/repo"
PY       = "/tmp/mario-venv/bin/python"

token = None
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")
except Exception:
    pass  # repo công khai hoặc chưa thêm secret

os.environ["GIT_TERMINAL_PROMPT"] = "0"
url = f"https://{token}@{REPO}.git" if token else f"https://{REPO}.git"

def git(*args):
    r = subprocess.run(["git", "-C", REPO_DIR, *args], capture_output=True, text=True)
    if r.returncode:
        message = r.stderr.replace(token, "***") if token else r.stderr
        raise RuntimeError(f"git {args[0]} lỗi. Repo riêng tư thì cần GITHUB_TOKEN.\\n{message}")

subprocess.run(["rm", "-rf", REPO_DIR], check=True)
os.makedirs(REPO_DIR)
git("init", "-q")
git("remote", "add", "origin", url)
git("config", "remote.origin.promisor", "true")
git("config", "remote.origin.partialCloneFilter", "blob:none")
git("sparse-checkout", "set", "--no-cone", "/mario_ppo/", "/scripts/", "/configs/", *@PATHS@)
git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
git("checkout", "-q", "FETCH_HEAD")
os.chdir(REPO_DIR)
@FOLDERS@
print("Đã lấy mã tại", COMMIT[:7])
'''

ENVIRONMENT = '''# Kaggle dùng Python và NumPy mới hơn nes-py hỗ trợ, nên tạo môi trường riêng đúng phiên bản đã khóa.
import json, shutil, sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
UV = shutil.which("uv")
subprocess.run([UV, "venv", "--clear", "--python", "3.12", "/tmp/mario-venv"], check=True)
subprocess.run([UV, "pip", "install", "--python", PY, "torch==2.15.0+cpu",
                "--index", "https://download.pytorch.org/whl/cpu"], check=True)
subprocess.run([UV, "pip", "install", "--python", PY, "numpy==1.26.4", "gymnasium==1.4.0", "mo-gymnasium==1.3.2",
                "gym-super-mario-bros==7.4.0", "nes-py==8.2.1", "opencv-python-headless==4.11.0.86",
                "omegaconf==2.4.0", "setuptools==78.1.0"], check=True)

locked = json.load(open("@DATA@/protocol.json"))["packages"]
got = json.loads(subprocess.check_output([PY, "-c",
    "import json, sys, importlib.metadata as m; print(json.dumps({p: m.version(p) for p in sys.argv[1:]}))", *locked]))
assert got == locked, (got, locked)

def run(*args):
    """Chạy một mô-đun của dự án, in log ngay khi có."""
    env = dict(os.environ, PYTHONPATH=REPO_DIR, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.Popen([PY, "-u", "-m", *map(str, args)], cwd=REPO_DIR, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="", flush=True)
    assert process.wait() == 0, "Lượt chạy lỗi, xem log phía trên"

print(got)
'''

RESTORE = '''# Nhận các lượt đã xong từ output của những notebook trước (Add Input).
from pathlib import Path

ROOT = "/kaggle/working/bayesian-search"
target = Path(ROOT) / "trials"
target.mkdir(parents=True, exist_ok=True)
for done in sorted(Path("/kaggle/input").rglob("bayesian-search/trials/*/trial.json")):
    destination = target / done.parent.name
    if destination.exists():
        same = (destination / "trial.json").read_bytes() == done.read_bytes()
        assert same, f"Hai kết quả khác nhau cho {done.parent.name}. Bỏ bớt input rồi chạy lại."
        continue
    shutil.copytree(done.parent, destination)
for chosen in Path("/kaggle/input").rglob("bayesian-search/chosen.json"):
    shutil.copy(chosen, Path(ROOT) / "chosen.json")
have = sorted(p.name for p in target.iterdir())
print("Đã có:", have or "chưa có lượt nào")
missing = [name for name in @NEED@ if name not in have]
assert not missing, f"Thiếu input: {missing}. Add Input output của các notebook đợt trước."
'''

QUICK_CHECK = '''# Chạy thử khoảng một phút để lỗi cài đặt lộ ra trước khi train nhiều giờ. Kết quả này bị bỏ.
run("scripts.ppo_validation.bayesian_search", "--stage", "init", "--only", 0, "--smoke", "--root", "/tmp/quick-check")
'''

SHOW = '''from IPython.display import Markdown, display
display(Markdown((Path(ROOT) / "RESULTS.md").read_text(encoding="utf-8")))
'''


def search(title, wave, args, need=(), hours="", note=""):
    intro = f"""# {title}

**{wave}** · Kaggle CPU · {hours}

{note}

{SETUP}

Lượt chưa xong khi hết giờ thì mở phiên mới của chính notebook này và Add Input output vừa rồi. Lượt đã xong được bỏ qua."""
    train = "report" not in args
    code = [RESTORE.replace("@NEED@", repr(list(need)))] + [QUICK_CHECK] * train
    code += [f'run("scripts.ppo_validation.bayesian_search", "--root", ROOT, *{args!r})\n', SHOW]
    return dict(intro=intro, files=SEARCH_FILES, paths=SEARCH_PATHS, code=code)


def branches(title, group, hours, note, part=1, parts=1):
    folder = group if parts == 1 else f"{group}_part{part}"
    args = [group] if parts == 1 else [group, "--part", f"{part}/{parts}"]
    code = [f'''from pathlib import Path
OUT = "/kaggle/working/branches"
# Chạy tiếp nếu Add Input output của phiên trước.
for old in Path("/kaggle/input").rglob("branches/{folder}/branches.csv"):
    shutil.copytree(old.parent, f"{{OUT}}/{folder}", dirs_exist_ok=True)
os.makedirs(OUT, exist_ok=True)
for name in ("protocol.json", "protocol_supplement.json"):
    shutil.copy("{DATA}/" + name, OUT)
run("scripts.ppo_validation.seven_action_branches", *{args!r}, "--root", OUT, "--workers", os.cpu_count())
''', f'run("scripts.ppo_validation.decision_metrics", "--data", f"{{OUT}}/{folder}", "--root", OUT)\n']
    if group == "test":
        code = code[:1]  # nhãn test chỉ mở sau khi Linh đóng băng mô hình
    return dict(intro=f"# {title}\n\n**Không train** · Kaggle CPU · {hours}\n\n{note}\n\n{SETUP}",
                files=BRANCH_FILES, paths=BRANCH_PATHS, code=code)


HOLDOUT_RUN = '''# Output Kaggle vòng 3 của Chi (Add Input). Mã kiểm đủ 15 checkpoint và SHA-256 từng bản trước khi chấm.
from pathlib import Path

records = sorted(Path("/kaggle/input").rglob("kaggle-run.json"))
print(len(records), "kaggle-run.json")
assert records, "Chưa Add Input output vòng 3 của Chi"
OUT = "/kaggle/working/round3-holdout"
run("scripts.ppo_validation.evaluate_checkpoints", "--chi-output", "/kaggle/input", "--out", OUT)
'''

HOLDOUT_SHOW = '''from IPython.display import Markdown, display
display(Markdown(Path(OUT, "RESULTS.md").read_text(encoding="utf-8")))
'''


HOLDOUT2_RUN = '''# Chạy tiếp nếu Add Input output của phiên trước cùng checkpoint. Log không in số cờ.
from pathlib import Path
OUT = "/kaggle/working/holdout2/@NAME@"
for old in Path("/kaggle/input").rglob("holdout2/@NAME@/states.csv"):
    shutil.copytree(old.parent, OUT, dirs_exist_ok=True)
run("scripts.ppo_validation.holdout2", "collect", "--checkpoint", "@NAME@", "--out", OUT, "--workers", os.cpu_count())
n = sum(1 for _ in open(f"{OUT}/branches.csv")) - 1
print(n, "nhánh. Đủ khi bằng số mốc đạt × 70. Tải cả thư mục holdout2/@NAME@ giao Cúc, không mở branches.csv.")
'''


def holdout2(name):
    folder = f"4-2-{name[0]}-s{name[1:]}"
    intro = f"""# Tập giữ riêng 2 · {name} · 6 lượt, tối đa 12 trạng thái × 7 hành động × 10 seed

**Không train** · Kaggle CPU · ước tính 1,5–3 giờ

Lượt, mốc x và seed 4801–4810 đọc từ `holdout2/episodes.csv` đã khóa. Mã kiểm SHA-256 checkpoint và bộ mã hóa trước khi chạy.
**Không mở `branches.csv`.** Giao Cúc cả thư mục `holdout2/{name}/`. Cúc export `states.csv` và `features.npz` cho Linh.

{SETUP}"""
    return dict(intro=intro, files=HOLDOUT2_FILES, code=[HOLDOUT2_RUN.replace("@NAME@", name)],
                paths=[f"/results/ppo-team-20261220/{folder}/checkpoints/", "/best_models/1-4/selected-20261204/"])


def holdout():
    intro = f"""# Chấm độc lập vòng 3 của Chi · 15 checkpoint × seed 9001–9003

**Không train** · Kaggle CPU · dưới 1 giờ

**Add Input:** output Kaggle vòng 3 của Chi, thư mục có `runs/<nhánh>-s<seed>/kaggle-run.json` và checkpoint bước 8.192.

Cách chấm đã khóa trong `round3_holdout.json` trước khi có kết quả: bộ chấm gốc, 20 lượt mỗi seed, so `learned_beta` với
`ppo_original`, `shuffled`, `fixed_mean_train` theo từng seed train. Không dùng kết quả này để chọn nhánh hay checkpoint.

{SETUP}"""
    return dict(intro=intro, files=HOLDOUT_FILES, paths=[], code=[HOLDOUT_RUN, HOLDOUT_SHOW])


INIT, RANDOM, BAYES = ([f"{k}-{j}" for j in range(5)] for k in ("init", "random", "bayes"))
CHECK = "Mỗi lượt train 602.112 bước rồi chấm 40 lượt validation."
NOTEBOOKS = {
    "wave1_branches_chi21": branches(
        "Lượt 21 của Chi · bảy hành động × 30 seed", "chi21", "khoảng 1 giờ",
        "Phát lại tới bước 242, ép từng nút rồi để mạng chơi tiếp. 10 seed dùng để chọn hành động, 20 seed khác để đo."),
    "wave1_branches_validation": branches(
        "Validation · 12 lượt, tối đa 24 trạng thái × 7 hành động × 10 seed", "validation", "ước tính 6–8 giờ",
        "Lượt và mốc x lấy từ bảng 100 lượt của nhóm. Chạy đủ seed 4201–4205, lưu riêng `branches_original.csv`, rồi chạy "
        "4206–4210 cho mọi trạng thái. Linh dùng tập này để chọn mô hình, không dùng để train."),
    **{f"wave1_branches_train_part{k}": branches(
        f"Train, phần {k}/3 · 20 lượt, tối đa 40 trạng thái × 7 hành động × 5 seed", "train", "ước tính 2,5–5 giờ",
        "Ba phần gộp lại là 60 lượt train của B11, C11, C33 trong bảng 100 lượt của nhóm. Chạy song song được. "
        f"Giao Linh cả `branches/train_part{k}/`.", k, 3) for k in (1, 2, 3)},
    **{f"wave1_branches_test_part{k}": branches(
        f"Test, phần {k}/2 · 14 lượt, tối đa 28 trạng thái × 7 hành động × 10 seed", "test", "ước tính 3–6 giờ",
        "Hai phần gộp lại là 28 lượt test của B11, C11, C33 và B33 trong bảng 100 lượt của nhóm. Log không in số cờ. "
        "**Chỉ giao Linh `states.csv` và `features.npz`.** Cúc giữ `branches.csv` tới khi nhận dự đoán đóng băng.", k, 2)
       for k in (1, 2)},
    "wave1_initial_points_0_1_2": search("Điểm khởi đầu 0, 1, 2", "Đợt 1", ["--stage", "init", "--only", 0, 1, 2],
                                         hours="khoảng 7 giờ", note=CHECK + " Điểm 0 là mốc B11."),
    "wave1_initial_points_3_4": search("Điểm khởi đầu 3, 4", "Đợt 1", ["--stage", "init", "--only", 3, 4],
                                       hours="khoảng 5 giờ", note=CHECK),
    "wave1_random_search_0_1_2": search("Random search 0, 1, 2", "Đợt 1", ["--stage", "random", "--only", 0, 1, 2],
                                        hours="khoảng 7 giờ", note=CHECK),
    "wave1_random_search_3_4": search("Random search 3, 4", "Đợt 1", ["--stage", "random", "--only", 3, 4],
                                      hours="khoảng 5 giờ", note=CHECK),
    "wave2_bayesian_optimization": search(
        "Bayesian Optimization, năm lượt lần lượt", "Đợt 2", ["--stage", "bayes"], INIT, "khoảng 11 giờ",
        "**Add Input:** output của hai notebook `wave1_initial_points_*`.\n\n" + CHECK
        + " Mỗi lượt cần kết quả lượt trước nên không chia nhỏ được."),
    **{f"wave3_baseline_random_seed{s}": search(
        f"Chấm cuối trước hai nhánh baseline và random, seed train {s}", "Đợt 3a, chạy cùng lúc với đợt 2",
        ["--stage", "final", "--final-seed", s, "--arms", "baseline", "random"], INIT + RANDOM, "khoảng 7–8 giờ",
        "**Add Input:** output của bốn notebook `wave1_initial_points_*` và `wave1_random_search_*`.\n\n"
        "Cấu hình baseline cố định, cấu hình random chỉ phụ thuộc init và random, nên không phải chờ Bayesian "
        "Optimization. Train mốc B11 và cấu hình random search chọn, mỗi bản 1.003.520 bước. Chấm 60 lượt trên seed chưa dùng.")
       for s in (201, 202, 203)},
    **{f"wave3_final_evaluation_seed{s}": search(
        f"Chấm cuối nhánh Bayesian Optimization, seed train {s}", "Đợt 3b",
        ["--stage", "final", "--final-seed", s], INIT + RANDOM + BAYES + [f"final-baseline-s{s}", f"final-random-s{s}"],
        "khoảng 4 giờ",
        f"**Add Input:** output của bốn notebook đợt 1, `wave2_bayesian_optimization` và `wave3_baseline_random_seed{s}`."
        "\n\nBaseline và random đã chấm ở đợt 3a nên được bỏ qua. Train cấu hình do Bayesian Optimization chọn, "
        "1.003.520 bước, chấm 60 lượt. Nếu nó trùng cấu hình nhánh khác thì dùng lại, không train.")
       for s in (201, 202, 203)},
    "wave4_report": search("Gộp kết quả", "Đợt 4", ["--stage", "report"],
                           INIT + RANDOM + BAYES + [f"final-{a}-s{s}" for s in (201, 202, 203) for a in ("baseline", "bayes", "random")],
                           "vài phút", "**Add Input:** output của mọi notebook train, gồm cả đợt 3a và 3b."),
    "round3_holdout_chi": holdout(),
    **{f"holdout2_branches_{n}": holdout2(n) for n in ("B11", "C11", "C33", "A11", "A33", "A22", "B33", "C22")},
    "optional_flag_bonus": search(
        "Kiểm riêng thưởng cờ 5 và 30", "Tùy chọn", ["--stage", "flag"], ["init-0"], "khoảng 5 giờ",
        "**Add Input:** output của `wave1_initial_points_0_1_2`.\n\nSo với lượt init-0 dùng thưởng cờ 10, cùng seed train. "
        "Mỗi mức chỉ có một seed nên chỉ để thăm dò."),
}


def cell(kind, text):
    data = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    return dict(data, execution_count=None, outputs=[]) if kind == "code" else data


def build(spec):
    folders = dict.fromkeys(Path(p).parent.as_posix() for p in spec["files"])
    makedirs = "\n".join(f'os.makedirs("{f}", exist_ok=True)' for f in folders)
    fill = lambda t: t.replace("@FOLDERS@", makedirs).replace("@COMMIT@", COMMIT).replace("@PATHS@", repr(spec["paths"])).replace("@DATA@", DATA)
    cells = [cell("markdown", spec["intro"]), cell("code", fill(CLONE))]
    cells += [cell("code", f"%%writefile {p}\n" + Path(p).read_text(encoding="utf-8")) for p in spec["files"]]
    cells += [cell("code", fill(c)) for c in [ENVIRONMENT, *spec["code"]]]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                           language_info=dict(name="python")), nbformat=4, nbformat_minor=5)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in NOTEBOOKS.items():
        path = OUT / f"{name}.ipynb"
        path.write_text(json.dumps(build(spec), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(path)
