"""TECHNICAL_NOTES 31.28: head on frozen features, SatMAE vs ImageNet ViT-L/16, decided on Matthew only.

    python scripts/satmae_head.py --sat <features\\satmae_post.npz> --img <features\\imagenet_post.npz> \
        --stage decide --out reports/results/satmae_frozen.json
    (write the decision into TECHNICAL_NOTES, commit)
    python scripts/satmae_head.py ... --stage test --out reports/results/satmae_frozen.json

Head: standardise (train-disaster mean/sd) -> Linear 1024-256 -> ReLU -> Dropout 0.2 -> Linear 256-4;
AdamW lr 1e-3, wd 1e-4, batch 512, 30 epochs, cosine; sqrt inverse class weights (as train.py); seeds 0-2;
no early stopping. Decision per setting: rule 31.2 (same rule() as scripts/experts_decide.py) on Matthew
macro-F1, SatMAE head (candidate) vs ImageNet head (reference). --stage test opens the test disasters only
after a decision file exists, and is report only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xbd_damage.final_report import metrics, paired_bootstrap  # noqa: E402
from xbd_damage.metrics import summarize  # noqa: E402

SETTINGS = {"michael": ["hurricane-michael"], "fires": ["santa-rosa-wildfire", "socal-fire"]}
VAL = "hurricane-matthew"
SEEDS = (0, 1, 2)
HP = {"hidden": 256, "dropout": 0.2, "lr": 1e-3, "wd": 1e-4, "batch": 512, "epochs": 30}


def load(path):
    z = np.load(path)
    return {"feat": z["feat"], "y": z["y"].astype(np.int64), "uid": z["uid"].astype(str),
            "tile": np.char.add(np.char.add(z["disaster"].astype(str), "/"), z["tile_id"].astype(str)),
            "disaster": z["disaster"].astype(str)}


def masks(d, setting, matthew_in_train=False):
    test = np.isin(d["disaster"], SETTINGS[setting])
    val = d["disaster"] == VAL
    train = ~test if matthew_in_train else ~test & ~val
    return train, val, test


def rule(cand, ref):
    c, r = np.array(cand), np.array(ref)
    diff, margin = c.mean() - r.mean(), max(c.std(ddof=1), r.std(ddof=1))
    above = int((c > r.mean()).sum())
    return {"candidate": c.tolist(), "reference": r.tolist(), "cand_mean": float(c.mean()), "ref_mean": float(r.mean()),
            "diff": float(diff), "margin": float(margin), "seeds_above": above, "kept": bool(diff > margin and above >= 2)}


def train_head(X, y, seed, device, hp=HP):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    counts = np.bincount(y, minlength=4).astype(float)
    w = (1.0 / np.maximum(counts, 1)) ** 0.5
    w = w / w.sum() * 4
    net = nn.Sequential(nn.Linear(X.shape[1], hp["hidden"]), nn.ReLU(), nn.Dropout(hp["dropout"]),
                        nn.Linear(hp["hidden"], 4)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    steps = hp["epochs"] * int(np.ceil(len(y) / hp["batch"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.tensor(y, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    net.train()
    for _ in range(hp["epochs"]):
        perm = torch.randperm(len(y), generator=g).to(device)
        for i in range(0, len(y), hp["batch"]):
            b = perm[i:i + hp["batch"]]
            opt.zero_grad()
            lossf(net(Xt[b]), yt[b]).backward()
            opt.step()
            sched.step()
    net.eval()

    @torch.no_grad()
    def predict(Xn):
        return torch.softmax(net(torch.tensor((Xn - mu) / sd, dtype=torch.float32, device=device)), 1).cpu().numpy()
    return predict, w.tolist()


def heads(d, setting, device, matthew_in_train=False):
    tr, _, _ = masks(d, setting, matthew_in_train)
    return [train_head(d["feat"][tr], d["y"][tr], s, device)[0] for s in SEEDS]


def decide(sat, img, setting, device):
    _, va, _ = masks(sat, setting)
    out = {"setting": setting, "n_train": int(masks(sat, setting)[0].sum()), "n_val": int(va.sum())}
    scores = {}
    for name, d in (("satmae", sat), ("imagenet", img)):
        scores[name] = [summarize(d["y"][va], p(d["feat"][va]).argmax(1))["macro_f1"] for p in heads(d, setting, device)]
    out["matthew_macro_f1"] = scores
    out["rule_31_2"] = rule(scores["satmae"], scores["imagenet"])
    return out


def _test_block(y, tile, pa, pb):
    cls = lambda p: {c: {"f1": v["f1"], "support": v["support"]}  # noqa: E731
                     for c, v in summarize(y, p.argmax(1))["per_class"].items()}
    ma, mb = metrics(pa, y), metrics(pb, y)
    return {"imagenet": {k: ma[k] for k in ("macro_f1", "macro_f1_3class", "damage_f1", "accuracy")},
            "satmae": {k: mb[k] for k in ("macro_f1", "macro_f1_3class", "damage_f1", "accuracy")},
            "per_class_imagenet": cls(pa), "per_class_satmae": cls(pb),
            "confusion_satmae": mb["confusion_matrix"], "confusion_imagenet": ma["confusion_matrix"],
            "bootstrap_satmae_minus_imagenet": paired_bootstrap(y, pa.argmax(1), pb.argmax(1), tile)}


def test(sat, img, setting, device, kept):
    _, _, te = masks(sat, setting)
    y, tile = sat["y"][te], sat["tile"][te]
    ens = {n: np.mean([p(d["feat"][te]) for p in heads(d, setting, device)], 0) for n, d in (("satmae", sat), ("imagenet", img))}
    out = {"n_test": int(te.sum()), "selection_heads": _test_block(y, tile, ens["imagenet"], ens["satmae"])}
    if kept:   # 31.28: refit with Matthew in training, reported next to the official number
        ref = {n: np.mean([p(d["feat"][te]) for p in heads(d, setting, device, True)], 0) for n, d in (("satmae", sat), ("imagenet", img))}
        out["refit_with_matthew"] = _test_block(y, tile, ref["imagenet"], ref["satmae"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sat", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["decide", "test"], required=True)
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sat, img = load(a.sat), load(a.img)
    assert np.array_equal(sat["uid"], img["uid"]) and np.array_equal(sat["y"], img["y"]), "feature files differ"
    out_p = Path(a.out)
    if a.stage == "decide":
        res = {"rule": "TECHNICAL_NOTES 31.28", "head": HP, "seeds": list(SEEDS),
               "decision": {s: decide(sat, img, s, dev) for s in SETTINGS}}
        for s, r in res["decision"].items():
            m = r["matthew_macro_f1"]
            print(f"{s}: satmae {np.round(m['satmae'], 4).tolist()} vs imagenet {np.round(m['imagenet'], 4).tolist()} "
                  f"diff {r['rule_31_2']['diff']:+.4f} margin {r['rule_31_2']['margin']:.4f} "
                  f"above {r['rule_31_2']['seeds_above']}/3 kept {r['rule_31_2']['kept']}")
    else:
        res = json.loads(out_p.read_text())          # the decision must already be written
        if "decision" not in res:
            raise SystemExit("run --stage decide first (and write it down) before the test")
        res["test"] = {s: test(sat, img, s, dev, res["decision"][s]["rule_31_2"]["kept"]) for s in SETTINGS}
        for s, r in res["test"].items():
            b = r["selection_heads"]
            ci = b["bootstrap_satmae_minus_imagenet"]["macro_f1"]
            print(f"{s} test: satmae {b['satmae']['macro_f1']:.4f} imagenet {b['imagenet']['macro_f1']:.4f} "
                  f"diff {ci['diff']:+.4f} [{ci['ci95'][0]:+.4f}, {ci['ci95'][1]:+.4f}]")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
