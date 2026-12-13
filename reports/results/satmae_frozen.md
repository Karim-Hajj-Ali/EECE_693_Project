# Satellite-pretrained backbone: SatMAE, frozen, with a trained head (TECHNICAL_NOTES 31.28, 31.29)

The TA suggested a satellite-pretrained backbone such as SatMAE. Its released ViT-Large/16 (fMoW-RGB,
non-temporal, about 300 M parameters, 224 px inputs) is too large to fine-tune on our 8 GB GPU, so we tested the
cheaper transfer-learning variant: freeze the encoder, extract one feature vector per building, and train only a
small head. The rule (31.28) was written and pushed before any feature was extracted; run 13 Dec 2026,
20:12-20:30 Beirut, on the training PC.

**Setup.** Post-disaster crops from crops64 (10 tier-1 disasters, 85,273 buildings), upsampled to 224 px,
normalised as each checkpoint expects; feature = mean of the patch tokens after the last block (1024-d), fp16,
no augmentation. Candidate: SatMAE `fmow_pretrain.pth` (epoch 799, Zenodo 7369797) loaded into timm
`vit_large_patch16_224` (nothing missing or unexpected after dropping the decoder). Reference: the same
architecture with ImageNet-21k -> 1k weights (`augreg_in21k_ft_in1k`). Only the pretraining differs.
Head: standardise (training-disaster statistics) -> 1024-256-4 MLP, ReLU, dropout 0.2, AdamW 1e-3, wd 1e-4,
batch 512, 30 epochs cosine, sqrt inverse class weights; seeds 0/1/2; no early stopping.

## Decision on Matthew (rule 31.2): not kept in either setting

| setting | SatMAE head, seeds 0/1/2 (mean) | ImageNet head, seeds 0/1/2 (mean) | diff | margin | seeds above | kept |
|---|---|---|---|---|---|---|
| michael | 0.244 / 0.239 / 0.242 (0.242) | 0.259 / 0.257 / 0.259 (0.258) | -0.0165 | 0.0022 | 0/3 | no |
| fires | 0.186 / 0.183 / 0.182 (0.184) | 0.259 / 0.257 / 0.263 (0.260) | -0.0762 | 0.0027 | 0/3 | no |

For scale: the fine-tuned ResNet-18 references score about 0.29-0.30 on Matthew (s1_ref96 0.303, fires base 0.293).

## Test (report only, after the decision was pushed; 3-seed ensembles of the selection heads)

Paired tile bootstrap, 1000 resamples (Michael 331 tiles, fires 596 tiles). The official models are shown for scale.

| test | model | macro-F1 | 3-class | no-damage F1 | minor F1 | major F1 | destroyed F1 |
|---|---|---|---|---|---|---|---|
| Michael (n = 6527 / 2288 / 854 / 331) | SatMAE frozen + head | 0.314 | 0.427 | 0.759 | 0.075 | 0.092 | 0.330 |
| | ImageNet frozen + head | 0.306 | 0.403 | 0.783 | 0.025 | 0.065 | 0.349 |
| | official (fine-tuned ResNet-18, ens. + TTA) | 0.405 | 0.522 | 0.747 | 0.341 | 0.178 | 0.355 |
| fires (n = 15761 / 147 / 95 / 3997) | SatMAE frozen + head | 0.302 | 0.405 | 0.745 | 0.009 | 0.012 | 0.442 |
| | ImageNet frozen + head | 0.345 | 0.463 | 0.817 | 0.006 | 0.015 | 0.540 |
| | official (fine-tuned ResNet-18, ens. + TTA) | 0.410 | 0.551 | 0.890 | 0.011 | 0.042 | 0.697 |

SatMAE minus ImageNet on the test: Michael +0.009 [-0.007, +0.025] (3-class +0.023 [+0.004, +0.043]);
fires -0.043 [-0.055, -0.031] (3-class -0.058 [-0.074, -0.043]).

**Reading.** Satellite pretraining did not help under our protocol. On Matthew it lost to the same ViT with
ImageNet weights in both settings, on every seed. On the Michael test it is level within the CI, and on the fires
it is clearly worse. Both frozen variants are far below our fine-tuned ResNet-18 (about 0.10 lower on the test),
so the gap is mainly frozen-vs-fine-tuned, not satellite-vs-ImageNet. Likely reasons (not tested): fMoW images
are about 0.3-1 m scenes of whole sites, while our inputs are 64 px crops of single buildings upsampled 3.5x to
224 px; and the damage cues (roof texture, debris) need features adapted to the task, which a frozen encoder
plus a small head cannot learn. A fair test of SatMAE would fine-tune it (or at least its last blocks), which did
not fit our GPU and time.
