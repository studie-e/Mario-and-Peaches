import csv
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.hien_wave1 import PUBLIC, STATE_FIELDS, bundle, check_part, read, write
from scripts.ppo_validation.decision_metrics import is_important


def test_public_output_aligns():
    counts = json.loads((PUBLIC / "counts.json").read_text())
    hashes = set()
    for split, n, positive in (("train",116,14), ("validation",22,6), ("test",55,None)):
        folder = PUBLIC / split
        states = read(folder/"states.csv")
        assert len(states)==counts[split]["kept"]==n
        assert not hashes.intersection(s["obs_hash"] for s in states)
        hashes.update(s["obs_hash"] for s in states)
        with np.load(folder/"features.npz", allow_pickle=False) as arr:
            assert arr["state_id"].tolist()==[s["state_id"] for s in states]
            assert arr["features"].shape==(n,512)
            assert np.isfinite(arr["features"]).all()
        if split == "test":
            assert {p.name for p in folder.iterdir()}=={"states.csv","features.npz"}
            assert set(states[0]) == set(STATE_FIELDS)
            assert not any(k.startswith("control") for k in states[0])
        else:
            metrics = read(folder/"metrics.csv")
            assert {s["state_id"] for s in states}=={s["state_id"] for s in metrics}
            assert sum(is_important(r["D"],.5) for r in metrics)==positive
            assert len(read(folder/"branches.csv")) == n*7*(5 if split=="train" else 10)
            if split=="validation":
                first=read(folder/"branches_original.csv")
                assert len(first)==770
                assert first==[r for r in read(folder/"branches.csv") if 4201<=int(r["continuation_seed"])<=4205]


def test_blind_archive(tmp_path):
    output=tmp_path/"handoff.zip"
    bundle(PUBLIC,output)
    with ZipFile(output) as z:
        assert z.testzip() is None
        assert sorted(x for x in z.namelist() if x.startswith("test/"))==["test/features.npz","test/states.csv"]
        with z.open("metrics.csv") as f:
            rows=list(csv.DictReader(io.TextIOWrapper(f)))
            assert len(rows)==138 and {r["split"] for r in rows}=={"train","validation"}


def test_reject_missing_action(tmp_path):
    src=PUBLIC/"train"
    # Make a complete part and drop a single action.
    states=[s for s in read(src/"states.csv") if int(s["prefix_seed"])<50020]
    ids={s["state_id"] for s in states}
    write(tmp_path/"states.csv",states)
    write(tmp_path/"branches.csv",[r for r in read(src/"branches.csv") if r["state_id"] in ids][1:])
    with pytest.raises(ValueError,match="thiếu 1 nhánh"):
        check_part(tmp_path,"train",(1,3))


def test_reward61_audit():
    root=PUBLIC.parents[1]/"reward61"
    data=json.loads((root/"audit.json").read_text())
    def records(tag):
        return json.loads((root/tag/"verified.json").read_text())["records"]
    baseline=records("B")
    assert len(baseline)==62 and baseline==records("B-repeat")
    for name in ("half","cap"):
        arm=records(name)
        assert arm[:60]==baseline[:60]
        assert arm[60]["actions"]==baseline[60]["actions"]
        assert arm[60]["obs"]==baseline[60]["obs"]
        assert arm[60]["model"]!=baseline[60]["model"]
        assert arm[61]["actions"]!=baseline[61]["actions"]
        assert data[name]["first_change_actions"]==62
        assert 0 < data[name]["gradient_cosine"] <= 1
    assert data["cap"]["gradient_delta_l2"]>data["half"]["gradient_delta_l2"]>0
