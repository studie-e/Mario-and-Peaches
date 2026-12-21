"""Notebook đã lưu phải trùng bản sinh từ mã hiện tại."""
import json
from pathlib import Path

import pytest

from scripts.ppo_validation.build_kaggle_notebook import NOTEBOOKS, OUT, build
from scripts.ppo_validation.experiment_protocol import ROOT, load


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_embeds_current_sources_and_is_valid_python(name):
    saved = json.loads((OUT / f"{name}.ipynb").read_text(encoding="utf-8"))
    assert saved == build(NOTEBOOKS[name]), "Chạy lại python -m scripts.ppo_validation.build_kaggle_notebook"
    embedded = {}
    for cell in saved["cells"]:
        text = "".join(cell["source"])
        if cell["cell_type"] != "code":
            continue
        assert "@" not in text.replace("{token}@{REPO}", "") or text.startswith("%%writefile"), "Còn chỗ chưa điền"
        if text.startswith("%%writefile "):
            head, body = text.split("\n", 1)
            embedded[head.split()[1]] = body
        else:
            compile(text, "cell", "exec")
    assert embedded == {p: Path(p).read_text(encoding="utf-8") for p in NOTEBOOKS[name]["files"]}


def test_no_stray_notebook():
    assert {p.stem for p in OUT.glob("*.ipynb")} == set(NOTEBOOKS)


def test_locked_protocol_matches_code():
    assert load(ROOT)["owner"] == "Cúc"
