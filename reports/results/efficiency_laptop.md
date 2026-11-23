| model | test macro-F1 | params (M) | GFLOPs / building | checkpoint (MB) | train s/epoch | train kJ/epoch | peak GPU MB train | peak GPU MB infer (batch 64) | GPU latency ms (batch 1) | CPU latency ms (batch 1) | test-set s (10000) | J / 1000 buildings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| post_only | 0.380 | 11.18 | 1.18 | 42.7 | 60.6 | 3.3 | 436 | 213 | 3.64 | 7.9 | 5.9 | 30 |
| early | 0.362 | 11.19 | 1.26 | 42.7 | 62.5 | 3.6 | 459 | 225 | 3.72 | 8.5 | 7.1 | 37 |
| siamese_resnet18 | 0.358 | 11.57 | 2.37 | 44.2 | 85.9 | 5.5 | 695 | 354 | 3.83 | 15.2 | 7.9 | 48 |
| siamese_resnet34 | 0.372 | 21.68 | 4.79 | 82.8 | 128.1 | 8.8 | 1040 | 393 | 6.51 | 27.7 | 11.1 | 72 |
| siamese_resnet50 | 0.392 | 25.08 | 5.34 | 96.0 | 185.1 | 13.2 | 2140 | 567 | 8.95 | 32.7 | 16.4 | 115 |
| siamese_mobilenet_v3 | 0.374 | 3.71 | 0.29 | 14.3 | 106.5 | 6.1 | 997 | 356 | 9.06 | 14.1 | 7.4 | 44 |
| siamese_efficientnet_b0 | 0.351 | 4.99 | 0.51 | 19.3 | 143.1 | 9.1 | 1913 | 490 | 12.29 | 20.6 | 9.9 | 64 |
