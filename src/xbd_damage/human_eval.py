"""Human-centred evaluation: can people tell the damage level from the same crops the model sees?

    # 1) build the labelling page (one HTML file, works offline, no install)
    python -m xbd_damage.human_eval make --shards data/crops --out reports/human_eval

    # 2) everyone opens reports/human_eval/label_buildings.html, labels the 120 buildings and clicks
    #    "Download my answers". Put the CSV files in reports/human_eval/answers/

    # 3) score humans against the xBD labels, against each other, and against the model
    python -m xbd_damage.human_eval score --dir reports/human_eval \
        --model-runs siamese=runs/siamese_*_s? post_only=runs/post_only_*_s? --fig-dir reports/figures

The sample is 120 test buildings, 30 per damage class (15 from hurricane-michael, 15 from the two
fires). The true labels are NOT in the HTML, they stay in sample_key.csv. Annotators see the 64 px
pre/post crops (scaled up on screen), exactly what the CNN gets, so the comparison is fair.
"""

from __future__ import annotations

import argparse
import base64
import glob
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .labels import DAMAGE_CLASSES
from .metrics import confusion_matrix, summarize
from .utils import load_shards, save_json

SETTINGS = {"michael": ["hurricane-michael"], "fires": ["santa-rosa-wildfire", "socal-fire"]}

# Short paraphrase of the xBD joint damage scale (Gupta et al. 2019), shown on the page.
SCALE = [
    ("no-damage", "No sign of water, structural damage, shingle damage or burn marks."),
    ("minor-damage", "Building partially burnt, water around it, some roof elements missing, or visible cracks."),
    ("major-damage", "Partial wall or roof collapse, encroaching flow, or surrounded by water or mud."),
    ("destroyed", "Scorched, completely collapsed, mostly covered by water or mud, or no longer there."),
]


# ----------------------------------------------------------------------------------------- statistics
def cohen_kappa(a: np.ndarray, b: np.ndarray, k: int = 4, weights: str | None = None) -> float:
    """Cohen's kappa; weights='quadratic' gives the ordinal version (big disagreements cost more)."""
    cm = confusion_matrix(a, b, k).astype(float)
    n = cm.sum()
    if n == 0:
        return float("nan")
    i, j = np.indices((k, k))
    w = ((i - j) ** 2) / (k - 1) ** 2 if weights == "quadratic" else (i != j).astype(float)
    expected = np.outer(cm.sum(1), cm.sum(0)) / n
    denom = (w * expected).sum()
    return float(1 - (w * cm).sum() / denom) if denom > 0 else float("nan")


def fleiss_kappa(labels: np.ndarray, k: int = 4) -> float:
    """labels: (items, raters) integer array, every item rated by every rater."""
    counts = np.stack([(labels == c).sum(1) for c in range(k)], axis=1).astype(float)
    n = labels.shape[1]
    p_item = ((counts * (counts - 1)).sum(1)) / (n * (n - 1))
    p_bar = p_item.mean()
    p_cat = counts.sum(0) / counts.sum()
    pe = (p_cat ** 2).sum()
    return float((p_bar - pe) / (1 - pe)) if pe < 1 else float("nan")


# ----------------------------------------------------------------------------------------- make
def _png_b64(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def choose_sample(shards: str, per_class_per_setting: int = 15, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows, images = [], []
    for setting, disasters in SETTINGS.items():
        d = load_shards(shards, disasters)
        for c in range(4):
            idx = np.flatnonzero(d["y"] == c)
            pick = rng.choice(idx, size=min(per_class_per_setting, len(idx)), replace=False)
            for i in pick:
                rows.append({"setting": setting, "disaster": d["disaster"][i], "tile_id": d["tile_id"][i],
                             "uid": d["uid"][i], "true_label": DAMAGE_CLASSES[c], "true_id": c,
                             "area_px": float(d["area"][i])})
                images.append(d["X"][i])
    order = rng.permutation(len(rows))
    key = pd.DataFrame([rows[i] for i in order])
    key.insert(0, "item", np.arange(1, len(key) + 1))
    return key, [images[i] for i in order]


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Building damage labelling</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1f;--mute:#666;--acc:#2f6fdb;--line:#ddd}
@media (prefers-color-scheme: dark){:root{--bg:#18181a;--card:#232326;--ink:#eee;--mute:#aaa;--acc:#6a9cff;--line:#3a3a3e}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,Segoe UI,Arial,sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}
h1{font-size:22px;margin:8px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:12px 0}
.pair{display:flex;gap:16px;flex-wrap:wrap;justify-content:center}
.pair figure{margin:0;text-align:center}
.pair img{width:min(320px,42vw);height:auto;image-rendering:auto;border-radius:6px;border:1px solid var(--line)}
.opts{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px;margin-top:14px}
button{font:inherit;padding:10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer;text-align:left}
button:hover{border-color:var(--acc)} button.sel{background:var(--acc);color:#fff;border-color:var(--acc)}
.nav{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:12px;flex-wrap:wrap}
.mute{color:var(--mute);font-size:13px} input{font:inherit;padding:8px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
table{border-collapse:collapse;font-size:13px} td{padding:4px 8px;vertical-align:top;border-top:1px solid var(--line)}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden} .bar>div{height:100%;background:var(--acc)}
</style></head><body><main>
<h1>Which damage level is this building?</h1>
<div class="card">
<p>You will see <b>__N__ buildings</b> from satellite images taken before and after a disaster (a hurricane or a wildfire).
The building is in the <b>centre</b> of each crop. Pick the damage level that fits best. These are the same small crops our model sees, so they are blurry on purpose. Go with your best guess, it takes about 20 minutes.</p>
<table>__SCALE__</table>
<p style="margin-top:12px">Your name or initials: <input id="who" placeholder="e.g. KHA"> <span class="mute">(saved in this browser, you can close the page and continue later)</span></p>
</div>
<div class="card" id="task">
<div class="nav"><b id="count"></b><span class="mute">Keys 1-4 pick a level, arrow keys move</span></div>
<div class="bar"><div id="prog" style="width:0"></div></div>
<div class="pair" style="margin-top:14px">
<figure><img id="pre" alt="before"><figcaption>before</figcaption></figure>
<figure><img id="post" alt="after"><figcaption>after</figcaption></figure>
</div>
<div class="opts" id="opts"></div>
<div class="nav"><button id="prev">Previous</button><button id="next">Next</button></div>
</div>
<div class="card"><button id="dl">Download my answers (CSV)</button> <span class="mute" id="done"></span></div>
</main>
<script>
const ITEMS = __ITEMS__;
const LABELS = __LABELS__;
const KEY = "xbd-human-eval-v1";
let st = {who: "", ans: {}, pos: 0};
try { st = Object.assign(st, JSON.parse(localStorage.getItem(KEY) || "{}")); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
const who = document.getElementById("who"); who.value = st.who || "";
who.oninput = () => { st.who = who.value.trim(); save(); };
const opts = document.getElementById("opts");
LABELS.forEach((l, i) => { const b = document.createElement("button"); b.textContent = (i + 1) + ". " + l; b.onclick = () => pick(i); opts.appendChild(b); });
function show() {
  const it = ITEMS[st.pos];
  document.getElementById("pre").src = "data:image/png;base64," + it.pre;
  document.getElementById("post").src = "data:image/png;base64," + it.post;
  [...opts.children].forEach((b, i) => b.classList.toggle("sel", st.ans[it.item] === i));
  const n = Object.keys(st.ans).length;
  document.getElementById("count").textContent = "Building " + (st.pos + 1) + " of " + ITEMS.length;
  document.getElementById("prog").style.width = (100 * n / ITEMS.length) + "%";
  document.getElementById("done").textContent = n + " of " + ITEMS.length + " answered";
}
function pick(i) { st.ans[ITEMS[st.pos].item] = i; save(); if (st.pos < ITEMS.length - 1) st.pos++; show(); }
document.getElementById("prev").onclick = () => { if (st.pos > 0) st.pos--; save(); show(); };
document.getElementById("next").onclick = () => { if (st.pos < ITEMS.length - 1) st.pos++; save(); show(); };
document.addEventListener("keydown", e => {
  if (e.target === who) return;
  if (["1","2","3","4"].includes(e.key)) pick(+e.key - 1);
  if (e.key === "ArrowRight") document.getElementById("next").click();
  if (e.key === "ArrowLeft") document.getElementById("prev").click();
});
document.getElementById("dl").onclick = () => {
  const name = (st.who || "anonymous").replace(/[^A-Za-z0-9_-]/g, "");
  const rows = ["annotator,item,label"].concat(ITEMS.map(it => name + "," + it.item + "," + (it.item in st.ans ? LABELS[st.ans[it.item]] : "")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n")], {type: "text/csv"}));
  a.download = "answers_" + name + ".csv"; a.click();
};
show();
</script></body></html>
"""


def cmd_make(args) -> None:
    out = Path(args.out)
    (out / "answers").mkdir(parents=True, exist_ok=True)
    key, images = choose_sample(args.shards, args.per_class, args.seed)
    key.to_csv(out / "sample_key.csv", index=False)
    items = [{"item": int(r.item), "pre": _png_b64(img[0]), "post": _png_b64(img[1])}
             for r, img in zip(key.itertuples(), images)]
    scale = "".join(f"<tr><td><b>{n}</b></td><td>{d}</td></tr>" for n, d in SCALE)
    html = (HTML.replace("__N__", str(len(items))).replace("__SCALE__", scale)
            .replace("__ITEMS__", json.dumps(items)).replace("__LABELS__", json.dumps(DAMAGE_CLASSES)))
    (out / "label_buildings.html").write_text(html, encoding="utf-8")
    print(f"{len(items)} buildings -> {out / 'label_buildings.html'} "
          f"({(out / 'label_buildings.html').stat().st_size / 1e6:.1f} MB); key in {out / 'sample_key.csv'}")
    print(key.groupby(["setting", "true_label"]).size().unstack().to_string())


# ----------------------------------------------------------------------------------------- score
def model_predictions(key: pd.DataFrame, groups: list[str]) -> dict[str, np.ndarray]:
    """Seed-ensemble predictions of each model group for the sampled buildings."""
    out = {}
    for g in groups:
        name, pat = g.split("=", 1)
        probs = {}
        for run in sorted(glob.glob(pat)):
            f = Path(run) / "test_predictions.npz"
            if not f.exists():
                continue
            z = np.load(f)
            for u, t, p in zip(z["uid"], z["tile_id"], z["probs"]):
                probs.setdefault((str(t), str(u)), []).append(p)
        pred = np.array([np.mean(probs[(t, u)], axis=0).argmax() if (t, u) in probs else -1
                         for t, u in zip(key.tile_id.astype(str), key.uid.astype(str))])
        if (pred >= 0).all():
            out[name] = pred
    return out


def cmd_score(args) -> None:
    d = Path(args.dir)
    key = pd.read_csv(d / "sample_key.csv")
    files = sorted((d / "answers").glob("*.csv"))
    if not files:
        raise SystemExit(f"no answer files in {d / 'answers'}")
    ann = {}
    for f in files:
        a = pd.read_csv(f)
        name = str(a["annotator"].iloc[0]) if "annotator" in a and len(a) else f.stem
        lab = a.set_index("item")["label"].reindex(key["item"])
        ann[name] = np.array([DAMAGE_CLASSES.index(x) if isinstance(x, str) and x in DAMAGE_CLASSES else -1 for x in lab])
    y = key["true_id"].to_numpy()
    res = {"n_items": int(len(key)), "annotators": {}, "models": {}}
    for name, p in ann.items():
        m = p >= 0
        s = summarize(y[m], p[m])
        res["annotators"][name] = {"answered": int(m.sum()), "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
                                   "kappa_vs_xbd": cohen_kappa(y[m], p[m]),
                                   "quadratic_kappa_vs_xbd": cohen_kappa(y[m], p[m], weights="quadratic"),
                                   "within_one_level": float((np.abs(y[m] - p[m]) <= 1).mean()),
                                   "confusion_matrix": s["confusion_matrix"]}
    full = np.stack([p for p in ann.values()], axis=1)
    complete = (full >= 0).all(1)
    if full.shape[1] >= 2 and complete.any():
        res["fleiss_kappa_between_annotators"] = fleiss_kappa(full[complete])
        names = list(ann)
        res["pairwise_kappa"] = {f"{names[i]} vs {names[j]}": cohen_kappa(full[complete, i], full[complete, j])
                                 for i in range(len(names)) for j in range(i + 1, len(names))}
        # majority vote of the humans (ties broken towards the more severe label, the cautious choice)
        maj = np.array([np.bincount(r, minlength=4)[::-1].argmax() for r in full[complete]])
        maj = 3 - maj
        res["human_majority"] = {"accuracy": float((maj == y[complete]).mean()),
                                 "macro_f1": summarize(y[complete], maj)["macro_f1"]}
    for name, p in model_predictions(key, args.model_runs).items():
        s = summarize(y, p)
        res["models"][name] = {"accuracy": s["accuracy"], "macro_f1": s["macro_f1"], "kappa_vs_xbd": cohen_kappa(y, p),
                               "quadratic_kappa_vs_xbd": cohen_kappa(y, p, weights="quadratic"),
                               "within_one_level": float((np.abs(y - p) <= 1).mean())}
        if "human_majority" in res:
            res["models"][name]["agreement_with_human_majority"] = float((p[complete] == maj).mean())

    # figure: humans vs models, per class recall
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    who = list(res["annotators"]) + [f"model: {m}" for m in res["models"]]
    acc = [res["annotators"][a]["accuracy"] for a in res["annotators"]] + [res["models"][m]["accuracy"] for m in res["models"]]
    qk = [res["annotators"][a]["quadratic_kappa_vs_xbd"] for a in res["annotators"]] + [res["models"][m]["quadratic_kappa_vs_xbd"] for m in res["models"]]
    x = np.arange(len(who))
    axes[0].bar(x - 0.2, acc, 0.4, label="accuracy")
    axes[0].bar(x + 0.2, qk, 0.4, label="quadratic kappa vs xBD")
    axes[0].axhline(0.25, ls="--", color="grey", lw=1)
    axes[0].set_xticks(x, who, rotation=20, ha="right", fontsize=8)
    axes[0].set_title("Agreement with the xBD labels on the same 120 buildings", fontsize=10)
    axes[0].legend(fontsize=8)
    pooled = np.concatenate([p for p in ann.values()])
    yy = np.tile(y, len(ann))
    cm = confusion_matrix(yy[pooled >= 0], pooled[pooled >= 0])
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    axes[1].imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            axes[1].text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=9,
                         color="white" if norm[i, j] > 0.5 else "black")
    short = ["no", "minor", "major", "destroyed"]
    axes[1].set_xticks(range(4), short)
    axes[1].set_yticks(range(4), short)
    axes[1].set_xlabel("human label")
    axes[1].set_ylabel("xBD label")
    axes[1].set_title("All annotators pooled (rows normalised)", fontsize=10)
    fig.tight_layout()
    Path(args.fig_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(args.fig_dir) / "human_eval.png", dpi=150)
    plt.close(fig)
    save_json(res, d / "human_eval_results.json")
    print(json.dumps({k: v for k, v in res.items() if k != "annotators"}, indent=2))
    for a, r in res["annotators"].items():
        print(f"{a}: acc {r['accuracy']:.3f}, macro-F1 {r['macro_f1']:.3f}, kappa {r['kappa_vs_xbd']:.3f}, "
              f"quadratic kappa {r['quadratic_kappa_vs_xbd']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--shards", default="data/crops")
    m.add_argument("--out", default="reports/human_eval")
    m.add_argument("--per-class", type=int, default=15, help="per class AND per setting (2 settings)")
    m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--dir", default="reports/human_eval")
    s.add_argument("--model-runs", nargs="*", default=[], help="name=glob of run dirs (seed ensemble)")
    s.add_argument("--fig-dir", default="reports/figures")
    args = ap.parse_args()
    cmd_make(args) if args.cmd == "make" else cmd_score(args)


if __name__ == "__main__":
    main()
