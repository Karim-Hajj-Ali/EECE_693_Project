# Phase 2 decision (hurricane-matthew macro-F1 only)

Written 2026-12-11T21:26+02:00.

## michael

| variant | seed 0 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|
| base | 0.2601 | 0.2580 | 0.2519 | 0.2567 | 0.0043 |
| c96 | 0.2531 | 0.2526 | 0.2719 | 0.2592 | 0.0110 |
| b:base | 0.2624 | 0.2592 | 0.2645 | 0.2620 | 0.0027 |
| c2inv | 0.2647 | 0.2469 | 0.2506 | 0.2541 | 0.0094 |
| c1hz | 0.2494 | 0.2633 | 0.2539 | 0.2556 | 0.0071 |
| mask96 | 0.2565 | 0.2409 | 0.2763 | 0.2579 | 0.0177 |
| r50 | 0.2569 | 0.2478 | 0.2633 | 0.2560 | 0.0078 |
| c5focal | 0.2694 | 0.2614 | 0.2523 | 0.2610 | 0.0085 |
| c6ord | 0.2832 | 0.2814 | 0.2609 | 0.2751 | 0.0124 |
| c7photo | 0.2693 | 0.2568 | 0.2785 | 0.2682 | 0.0109 |
| c8clahe | 0.2659 | 0.2666 | 0.2503 | 0.2609 | 0.0092 |

| candidate | reference | verdict |
|---|---|---|
| c2inv | base | not kept: diff -0.0026 vs margin 0.0094; 1/3 seeds above the reference mean |
| c1hz | base | not kept: diff -0.0011 vs margin 0.0071; 1/3 seeds above the reference mean |
| mask96 | c96 | not kept: diff -0.0013 vs margin 0.0177; 1/3 seeds above the reference mean |
| r50 | base | not kept: diff -0.0006 vs margin 0.0078; 2/3 seeds above the reference mean |
| c5focal | b:base | not kept: diff -0.0010 vs margin 0.0085; 1/3 seeds above the reference mean |
| c6ord | b:base | KEPT: diff +0.0131 vs margin 0.0124; 2/3 seeds above the reference mean |
| c7photo | b:base | not kept: diff +0.0062 vs margin 0.0109; 2/3 seeds above the reference mean |
| c8clahe | b:base | not kept: diff -0.0011 vs margin 0.0092; 2/3 seeds above the reference mean |

- **choice for michael: c6ord**

## fires

| variant | seed 0 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|
| base | 0.2917 | 0.2900 | 0.3051 | 0.2956 | 0.0083 |
| c96 | 0.2868 | 0.2813 | 0.2774 | 0.2819 | 0.0047 |
| b:base | 0.2770 | 0.2980 | 0.3048 | 0.2933 | 0.0145 |
| c2inv | 0.2835 | 0.2843 | 0.2838 | 0.2839 | 0.0004 |
| c1hz | 0.2740 | 0.2809 | 0.2946 | 0.2832 | 0.0105 |
| c1hznp | 0.2819 | 0.2707 | 0.2851 | 0.2792 | 0.0076 |
| mask96 | 0.2623 | 0.2680 | 0.2936 | 0.2746 | 0.0167 |
| r50 | 0.2638 | 0.2738 | 0.2662 | 0.2679 | 0.0052 |
| c5focal | 0.2813 | 0.2820 | 0.2862 | 0.2832 | 0.0026 |
| c6ord | 0.2910 | 0.2991 | 0.3107 | 0.3003 | 0.0099 |
| c7photo | 0.2800 | 0.2828 | 0.3052 | 0.2893 | 0.0138 |
| c8clahe | 0.2822 | 0.2928 | 0.2775 | 0.2842 | 0.0078 |

| candidate | reference | verdict |
|---|---|---|
| c2inv | base | not kept: diff -0.0118 vs margin 0.0083; 0/3 seeds above the reference mean |
| c1hz | base | not kept: diff -0.0125 vs margin 0.0105; 0/3 seeds above the reference mean |
| c1hznp | base | not kept: diff -0.0164 vs margin 0.0083; 0/3 seeds above the reference mean |
| mask96 | c96 | not kept: diff -0.0072 vs margin 0.0167; 1/3 seeds above the reference mean |
| r50 | base | not kept: diff -0.0277 vs margin 0.0083; 0/3 seeds above the reference mean |
| c5focal | b:base | not kept: diff -0.0101 vs margin 0.0145; 0/3 seeds above the reference mean |
| c6ord | b:base | not kept: diff +0.0070 vs margin 0.0145; 2/3 seeds above the reference mean |
| c7photo | b:base | not kept: diff -0.0040 vs margin 0.0145; 1/3 seeds above the reference mean |
| c8clahe | b:base | not kept: diff -0.0091 vs margin 0.0145; 0/3 seeds above the reference mean |

- **choice for fires: base**
