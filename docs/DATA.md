# Getting xBD

xBD (xView2 challenge dataset) is distributed by the xView2 organisers and requires accepting its licence.
Download it yourself from the official site (https://xview2.org, free registration) and unpack it so the
layout is:

```
data/xbd/
  train/  images/  labels/
  tier3/  images/  labels/      # optional extra training data
  hold/   images/  labels/      # optional
  test/   images/  labels/      # optional (labels are public for the challenge test split)
```

Each tile `<disaster>_<id>` has `*_pre_disaster.png`, `*_post_disaster.png` (1024x1024) and a label JSON per
image. Only the `*_post_disaster.json` files carry damage labels (`no-damage`, `minor-damage`,
`major-damage`, `destroyed`; `un-classified` buildings are dropped by our parser).

The dataset is licensed for non-commercial use; **never commit it** (`data/` is git-ignored).

## Build the working files

```bash
export PYTHONPATH=src
python -m xbd_damage.index --root data/xbd --out data/index.csv           # one row per building
python -m xbd_damage.crops --index data/index.csv --out data/crops --size 64 --max-per-disaster 10000
python -m xbd_damage.eda   --index data/index.csv --shards data/crops --out reports
```

`--max-per-disaster` is a uniform random subsample, so the natural (very imbalanced) class mix is kept.
Raise it, or set it to 0, if you have the disk space and time.

## Choosing held-out disasters

`eda` prints the disasters present and their class mixes. Pick test disasters that are different in type
(e.g. a flood or tsunami vs hurricanes) so the test measures real cross-disaster generalisation, and
document why in the report. Run several choices (leave-one-disaster-out) for robust numbers.
