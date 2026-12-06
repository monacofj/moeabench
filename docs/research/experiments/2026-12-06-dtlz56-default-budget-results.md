# Default-budget higher-dimensional candidate qualification

2026-12-06. Source 1be1c844608724e5a597b24868a9435295d120ba. Both local attempts published to issue 216:
- [First attempt](https://github.com/monacofj/moeabench/tree/evidence/testing/gt-1be1c8446087-Oy5ffBLu-attempt-vVTO0xpT/evidence/testing/gt-1be1c8446087-Oy5ffBLu-attempt-vVTO0xpT)
- [Second attempt](https://github.com/monacofj/moeabench/tree/evidence/testing/gt-1be1c8446087-WLgSsJxj-attempt-lUEBUwHP/evidence/testing/gt-1be1c8446087-WLgSsJxj-attempt-lUEBUwHP)

All ten tasks completed successfully; 41/41 numerical stability checks
passed in the first attempt. Thirty configurations, 22,560 row
occurrences per attempt, all globally PF by the rational classifier
with replay, zero dominated and unresolved selected points, all
independent objective alignments and deterministic replays passed.
Cross-attempt decision and objective digests and membership counts
matched in all 30 configurations (summary comparison). This review
does not independently replay all 824 manifest entries. Same-platform
repeatability is not portability.

## Measurements

Raw Euclidean finite positive-radius target maximum / mean (number of
certified targets). CV: within-positive-radius nearest-neighbor spacing
coefficient of variation. IGD/IGD+ use the combined finite challenge
targets and full reference.

| Problem | M | K | n | PF rows | Seed 17831 | Seed 17903 | CV | IGD | IGD+ |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| DTLZ5 | 5 | 1 | 2000 | 2000 | 0.03197 / 0.01547 (48) | 0.03039 / 0.01979 (13) | 0.07428 | 0.01449 | 0.00476 |
| DTLZ5 | 5 | 5 | 128 | 128 | 0.18649 / 0.11980 (46) | 0.16116 / 0.12408 (11) | 0.11371 | 0.10808 | 0.03042 |
| DTLZ5 | 5 | 10 | 128 | 128 | 0.30220 / 0.19674 (44) | 0.23510 / 0.18305 (10) | 0.08333 | 0.17156 | 0.03514 |
| DTLZ5 | 6 | 1 | 2000 | 2000 | 0.04713 / 0.02656 (72) | 0.09862 / 0.02731 (49) | 0.07006 | 0.02520 | 0.00867 |
| DTLZ5 | 6 | 5 | 128 | 128 | 0.29043 / 0.14267 (74) | 0.26140 / 0.13473 (45) | 0.09069 | 0.13205 | 0.04228 |
| DTLZ5 | 6 | 10 | 128 | 128 | 0.58227 / 0.22949 (69) | 0.50548 / 0.23136 (46) | 0.11504 | 0.21648 | 0.05054 |
| DTLZ5 | 10 | 1 | 2000 | 2000 | 0.06280 / 0.03062 (70) | 0.11243 / 0.03112 (65) | 0.09657 | 0.02914 | 0.00930 |
| DTLZ5 | 10 | 5 | 128 | 128 | 0.42193 / 0.15022 (70) | 0.72526 / 0.14883 (65) | 0.18521 | 0.14223 | 0.04256 |
| DTLZ5 | 10 | 10 | 128 | 128 | 0.82820 / 0.24606 (67) | 1.32537 / 0.27278 (64) | 0.19826 | 0.24528 | 0.05489 |
| DTLZ5 | 20 | 1 | 2000 | 2000 | 0.07488 / 0.02864 (50) | 0.07861 / 0.02920 (52) | 0.18148 | 0.02682 | 0.00858 |
| DTLZ5 | 20 | 5 | 128 | 128 | 0.48001 / 0.13797 (52) | 0.50617 / 0.14669 (59) | 0.23171 | 0.13428 | 0.03715 |
| DTLZ5 | 20 | 10 | 128 | 128 | 0.71673 / 0.24363 (53) | 0.71572 / 0.25088 (57) | 0.38410 | 0.23189 | 0.05654 |
| DTLZ5 | 40 | 1 | 2000 | 2000 | 0.07493 / 0.02532 (50) | 0.07817 / 0.02449 (47) | 0.22836 | 0.02302 | 0.00666 |
| DTLZ5 | 40 | 5 | 128 | 128 | 0.39066 / 0.12642 (50) | 0.46696 / 0.12806 (53) | 0.26177 | 0.11944 | 0.02947 |
| DTLZ5 | 40 | 10 | 128 | 128 | 1.58014 / 0.22051 (50) | 0.75938 / 0.19702 (54) | 0.26686 | 0.19477 | 0.04353 |
| DTLZ6 | 5 | 1 | 2000 | 2000 | 0.31108 / 0.08191 (42) | 0.29851 / 0.08095 (12) | 0.07785 | 0.07116 | 0.01678 |
| DTLZ6 | 5 | 5 | 128 | 128 | 0.58331 / 0.35862 (31) | 0.46720 / 0.33500 (7) | 0.12353 | 0.29591 | 0.05502 |
| DTLZ6 | 5 | 10 | 128 | 128 | 0.92630 / 0.44020 (15) | 0.65939 / 0.45395 (3) | 0.15624 | 0.31210 | 0.06164 |
| DTLZ6 | 6 | 1 | 2000 | 2000 | 0.30964 / 0.10375 (74) | 0.13343 / 0.08732 (46) | 0.07566 | 0.09136 | 0.03078 |
| DTLZ6 | 6 | 5 | 128 | 128 | 1.07259 / 0.41883 (49) | 0.92076 / 0.40928 (26) | 0.13455 | 0.37727 | 0.08389 |
| DTLZ6 | 6 | 10 | 128 | 128 | 0.88375 / 0.43952 (32) | 2.23421 / 0.53016 (14) | 0.09974 | 0.40068 | 0.11543 |
| DTLZ6 | 10 | 1 | 2000 | 2000 | 0.30622 / 0.13208 (72) | 0.54362 / 0.13459 (63) | 0.12156 | 0.12579 | 0.04813 |
| DTLZ6 | 10 | 5 | 128 | 128 | 0.86595 / 0.40988 (46) | 2.67416 / 0.47442 (43) | 0.18431 | 0.40623 | 0.09894 |
| DTLZ6 | 10 | 10 | 128 | 128 | 0.73725 / 0.43977 (21) | 5.32044 / 0.73303 (22) | 0.25242 | 0.50023 | 0.15191 |
| DTLZ6 | 20 | 1 | 2000 | 2000 | 0.25853 / 0.15102 (49) | 0.32740 / 0.14919 (57) | 0.26150 | 0.13951 | 0.05050 |
| DTLZ6 | 20 | 5 | 128 | 128 | 1.12659 / 0.47315 (34) | 1.10142 / 0.46953 (40) | 0.48773 | 0.42705 | 0.11068 |
| DTLZ6 | 20 | 10 | 128 | 128 | 1.35560 / 0.58897 (16) | 1.34811 / 0.57864 (21) | 0.14559 | 0.48277 | 0.16657 |
| DTLZ6 | 40 | 1 | 2000 | 2000 | 0.37146 / 0.20727 (50) | 0.38722 / 0.17930 (50) | 0.28736 | 0.17896 | 0.04961 |
| DTLZ6 | 40 | 5 | 128 | 128 | 3.10591 / 0.73497 (27) | 3.18244 / 0.65707 (33) | 0.26382 | 0.61290 | 0.11181 |
| DTLZ6 | 40 | 10 | 128 | 128 | 1.07643 / 0.79056 (15) | 6.09882 / 0.90181 (21) | 0.23557 | 0.70332 | 0.16121 |

![Default-budget observed coverage](../figures/2026-12-06-dtlz56-default-budget-coverage.svg)

All K=1 default-budget configurations pass membership. Higher K has
only 128-point evidence; large finite gaps and sparse certified
challenge sets (as few as three positive-radius targets) are not
adequacy certificates. Complete positive-radius component support and
absolute quantitative acceptance remain unverified. The sufficient
construction is not a proof of complete front parametrization.

## Closure boundary

No more algorithm comparisons. The current public scalarizer has a
known membership defect, while the new candidate has verified
membership in the tested configurations but unverified complete
component support. ADR 0057 requires component support and ADR 0059
requires reviewed, justified acceptance criteria. Do not infer an
absolute tolerance from the observed gaps or silently replace the
public generator with a subset-only reference. The next decision
concerns the bounded acceptance matrix, the mathematical
component-support criterion, and production dispatch.
