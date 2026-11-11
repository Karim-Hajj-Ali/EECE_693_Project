### post_only (3 seeds)

| factor | group | n (tiles) | accuracy [95% CI] | macro-F1 | damaged share | missed damage | false alarms |
|---|---|---|---|---|---|---|---|
| crop at tile edge | fully inside | 8316 (323) | 0.608 [0.581, 0.631] | 0.369 | 0.35 | 0.66 | 0.17 |
| crop at tile edge | <25% padding | 923 (277) | 0.595 [0.554, 0.631] | 0.342 | 0.38 | 0.77 | 0.11 |
| crop at tile edge | >=25% padding | 761 (265) | 0.660 [0.623, 0.701] | 0.298 | 0.27 | 0.76 | 0.14 |
| building size | Q1 smallest | 2500 (303) | 0.584 [0.554, 0.619] | 0.368 | 0.30 | 0.41 | 0.31 |
| building size | Q2 | 2500 (288) | 0.598 [0.557, 0.630] | 0.364 | 0.37 | 0.66 | 0.16 |
| building size | Q3 | 2500 (287) | 0.652 [0.625, 0.681] | 0.349 | 0.33 | 0.79 | 0.08 |
| building size | Q4 largest | 2500 (305) | 0.607 [0.576, 0.637] | 0.344 | 0.38 | 0.82 | 0.07 |
| pre image off-nadir | 20 deg | 6841 (245) | 0.549 [0.527, 0.571] | 0.361 | 0.42 | 0.66 | 0.20 |
| pre image off-nadir | 25 deg | 3159 (86) | 0.743 [0.701, 0.792] | 0.325 | 0.20 | 0.75 | 0.10 |
| pre to post gap | 318 days | 6841 (245) | 0.549 [0.527, 0.571] | 0.361 | 0.42 | 0.66 | 0.20 |
| pre to post gap | 373 days | 3159 (86) | 0.743 [0.701, 0.792] | 0.325 | 0.20 | 0.75 | 0.10 |

### early (3 seeds)

| factor | group | n (tiles) | accuracy [95% CI] | macro-F1 | damaged share | missed damage | false alarms |
|---|---|---|---|---|---|---|---|
| crop at tile edge | fully inside | 8316 (323) | 0.614 [0.589, 0.640] | 0.395 | 0.35 | 0.58 | 0.19 |
| crop at tile edge | <25% padding | 923 (277) | 0.577 [0.541, 0.615] | 0.340 | 0.38 | 0.70 | 0.16 |
| crop at tile edge | >=25% padding | 761 (265) | 0.666 [0.625, 0.706] | 0.327 | 0.27 | 0.75 | 0.13 |
| building size | Q1 smallest | 2500 (303) | 0.602 [0.568, 0.636] | 0.371 | 0.30 | 0.40 | 0.28 |
| building size | Q2 | 2500 (288) | 0.599 [0.564, 0.628] | 0.381 | 0.37 | 0.54 | 0.22 |
| building size | Q3 | 2500 (287) | 0.648 [0.617, 0.677] | 0.396 | 0.33 | 0.70 | 0.13 |
| building size | Q4 largest | 2500 (305) | 0.610 [0.582, 0.639] | 0.376 | 0.38 | 0.73 | 0.11 |
| pre image off-nadir | 20 deg | 6841 (245) | 0.546 [0.529, 0.563] | 0.379 | 0.42 | 0.58 | 0.24 |
| pre image off-nadir | 25 deg | 3159 (86) | 0.763 [0.721, 0.812] | 0.364 | 0.20 | 0.69 | 0.10 |
| pre to post gap | 318 days | 6841 (245) | 0.546 [0.529, 0.563] | 0.379 | 0.42 | 0.58 | 0.24 |
| pre to post gap | 373 days | 3159 (86) | 0.763 [0.721, 0.812] | 0.364 | 0.20 | 0.69 | 0.10 |

### siamese (3 seeds)

| factor | group | n (tiles) | accuracy [95% CI] | macro-F1 | damaged share | missed damage | false alarms |
|---|---|---|---|---|---|---|---|
| crop at tile edge | fully inside | 8316 (323) | 0.618 [0.589, 0.644] | 0.369 | 0.35 | 0.67 | 0.15 |
| crop at tile edge | <25% padding | 923 (277) | 0.596 [0.558, 0.634] | 0.339 | 0.38 | 0.73 | 0.12 |
| crop at tile edge | >=25% padding | 761 (265) | 0.683 [0.642, 0.730] | 0.338 | 0.27 | 0.74 | 0.12 |
| building size | Q1 smallest | 2500 (303) | 0.601 [0.571, 0.635] | 0.370 | 0.30 | 0.43 | 0.28 |
| building size | Q2 | 2500 (288) | 0.602 [0.564, 0.631] | 0.356 | 0.37 | 0.64 | 0.15 |
| building size | Q3 | 2500 (287) | 0.666 [0.636, 0.694] | 0.370 | 0.33 | 0.79 | 0.06 |
| building size | Q4 largest | 2500 (305) | 0.616 [0.586, 0.649] | 0.339 | 0.38 | 0.82 | 0.06 |
| pre image off-nadir | 20 deg | 6841 (245) | 0.554 [0.531, 0.574] | 0.362 | 0.42 | 0.65 | 0.19 |
| pre image off-nadir | 25 deg | 3159 (86) | 0.767 [0.722, 0.811] | 0.322 | 0.20 | 0.81 | 0.07 |
| pre to post gap | 318 days | 6841 (245) | 0.554 [0.531, 0.574] | 0.362 | 0.42 | 0.65 | 0.19 |
| pre to post gap | 373 days | 3159 (86) | 0.767 [0.722, 0.811] | 0.322 | 0.20 | 0.81 | 0.07 |
