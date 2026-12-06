# DTLZ5/6 diversification experiment: local reference results

2026-12-06, PR #212. Protocol: [factorial design](2026-12-06-dtlz56-diversification.md).
Source revision: `8bf6933a3a544a9ff1b2496be299991ce993eb30`. Published attempt:
[gt-8bf6933a3a54-L1UPFZQL-attempt-eAFUF4KJ](https://github.com/monacofj/moeabench/tree/evidence/testing/gt-8bf6933a3a54-L1UPFZQL-attempt-eAFUF4KJ/evidence/testing/gt-8bf6933a3a54-L1UPFZQL-attempt-eAFUF4KJ).
Image: `sha256:c140b29dc19539a90cfca4d670e36e13f250e595e52dac4289fb4db9d7cd7f9c`.
The source-bound operational report records exit 0, 41/41 basic numerical
stability tests, all six tasks completed (7.7–58.3 s each), and 77.167 s
of host telemetry. Manifest lists 155 artifacts (6,445,550 bytes). All seven
non-skipped hosted checks for the same revision passed; two native checks
were skipped in draft mode. The six JSON summaries were retrieved and
cross-checked for counts and alignment. This is review of published
reports, not an independent re-execution or byte-level verification
of every archived certificate or manifest entry.

## Membership and angle extension

All 24 references have 128 distinct objective rows, with original-equation
alignment passed and 128 global PF certificates per reference; zero
dominated and zero unresolved selected rows. 1411 distinct decisions
within configurations were audited across the four treatments
(3,072 row occurrences). 55/318 angle-extension proposals
were accepted by replayed certificates; the rest were dominated. This
shows feasibility of extending beyond a numerical sufficient-angle
boundary, not proof of an exact strict domain inclusion.

| Problem | M | Accepted | Dominated | Unverified | C selected | D selected | Unique selected rows audited |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DTLZ5 | 10 | 2 | 62 | 0 | 2 | 0 | 232 |
| DTLZ5 | 20 | 6 | 58 | 0 | 4 | 0 | 231 |
| DTLZ5 | 40 | 7 | 57 | 0 | 3 | 2 | 232 |
| DTLZ6 | 10 | 7 | 57 | 0 | 4 | 2 | 237 |
| DTLZ6 | 20 | 13 | 23 | 0 | 7 | 0 | 235 |
| DTLZ6 | 40 | 20 | 6 | 0 | 10 | 1 | 244 |

## Finite positive-radius coverage

Each cell is maximum / arithmetic mean raw Euclidean nearest-reference
distance. Smaller is better. The same finite target set is used across
all arms at each configuration and seed. Unit anchors are unchanged
(22 per reference); positive-radius counts are 106 per reference.
Target sets share the unit anchors, but overlapping positive decision
rows were excluded from the second set.

| Problem | M | Target seed | Certified positive targets | A | B | C | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DTLZ5 | 10 | 17581 | 33 | 0.104356 / 0.040182 | 0.087845 / 0.043547 | 0.104356 / 0.040182 | 0.087845 / 0.043547 |
| DTLZ5 | 10 | 17603 | 31 | 0.137954 / 0.042199 | 0.136482 / 0.044193 | 0.137954 / 0.041671 | 0.136482 / 0.044193 |
| DTLZ5 | 20 | 17581 | 31 | 0.098945 / 0.036370 | 0.105458 / 0.034564 | 0.098945 / 0.036370 | 0.105458 / 0.034564 |
| DTLZ5 | 20 | 17603 | 30 | 0.092303 / 0.038157 | 0.094903 / 0.038540 | 0.092303 / 0.038157 | 0.094903 / 0.038540 |
| DTLZ5 | 40 | 17581 | 25 | 0.109311 / 0.036554 | 0.098366 / 0.034219 | 0.109311 / 0.036554 | 0.098366 / 0.034219 |
| DTLZ5 | 40 | 17603 | 25 | 0.166653 / 0.046585 | 0.138168 / 0.041781 | 0.166653 / 0.046585 | 0.138168 / 0.041781 |
| DTLZ6 | 10 | 17581 | 33 | 0.426507 / 0.213618 | 0.364116 / 0.198133 | 0.426507 / 0.210938 | 0.364116 / 0.199550 |
| DTLZ6 | 10 | 17603 | 25 | 0.514402 / 0.225867 | 0.535210 / 0.225539 | 0.514402 / 0.225867 | 0.525978 / 0.225232 |
| DTLZ6 | 20 | 17581 | 28 | 0.460782 / 0.279379 | 0.364601 / 0.212148 | 0.460782 / 0.279077 | 0.364601 / 0.212148 |
| DTLZ6 | 20 | 17603 | 24 | 0.430842 / 0.211066 | 0.324939 / 0.199863 | 0.430842 / 0.215020 | 0.324939 / 0.199863 |
| DTLZ6 | 40 | 17581 | 28 | 0.520342 / 0.343612 | 0.442895 / 0.303727 | 0.520342 / 0.343612 | 0.442895 / 0.303727 |
| DTLZ6 | 40 | 17603 | 23 | 0.499508 / 0.346083 | 0.434885 / 0.273547 | 0.499508 / 0.346083 | 0.434885 / 0.273547 |

![Positive-radius distance changes relative to A](../figures/2026-12-06-dtlz56-diversification-coverage.svg)

B improves both maximum and mean in both target sets for DTLZ5 M40,
DTLZ6 M20 and DTLZ6 M40. For the second target set at DTLZ6 M20, B
reduces maximum distance by 24.6%
and mean by 5.3%; at M40, by
12.9% and 21.0%.
DTLZ6 M10 first target set improves, but held-out maximum increases by
4.0%. DTLZ5 M10 mean increases on both
sets; M20 has mixed outcomes. Thus pool enlargement is promising,
not a uniform coverage improvement. C produces little change; D equals
B on most coverage measurements, with mixed differences for DTLZ6 M10.
The accepted angular extension candidates are seldom selected from the
larger pool. This design cannot exclude benefits of other angular
or inner-shape proposals.

## Regularity

Mean nearest-neighbor spacing / population CV on positive-radius rows.
Higher spacing means wider nearest-neighbor separation, not automatically
better coverage. CV is dimensionless; lower means more uniform observed
nearest-neighbor distances, not uniform measure over the entire PF.

| Problem | M | A | B | C | D |
| --- | ---: | ---: | ---: | ---: | ---: |
| DTLZ5 | 10 | 0.067206 / 0.184466 | 0.094715 / 0.085206 | 0.066740 / 0.188507 | 0.094715 / 0.085206 |
| DTLZ5 | 20 | 0.061008 / 0.324189 | 0.081179 / 0.164717 | 0.061035 / 0.322141 | 0.081179 / 0.164717 |
| DTLZ5 | 40 | 0.053114 / 0.181561 | 0.077036 / 0.193732 | 0.054593 / 0.191047 | 0.077561 / 0.190868 |
| DTLZ6 | 10 | 0.158150 / 0.244569 | 0.237483 / 0.188081 | 0.158748 / 0.229781 | 0.237589 / 0.187842 |
| DTLZ6 | 20 | 0.124319 / 0.433128 | 0.201724 / 0.151879 | 0.128153 / 0.413182 | 0.201724 / 0.151879 |
| DTLZ6 | 40 | 0.116926 / 0.259825 | 0.177339 / 0.253726 | 0.121789 / 0.246814 | 0.177060 / 0.254317 |

B increases mean spacing in all six cases and reduces CV in five;
DTLZ5 M40 CV increases slightly. The very small finite challenge sets
(23–33 positive targets per set) and fixed K=1, n=128, constrain
generalization. No continuous coverage certificate, production
replacement, release certificate or full performance-worker
qualification follows from this experiment.

## Next scientific decision

Use larger proposal pools as a promising basis for the next experiment,
but change the selection objective before increasing cardinality to 2,000:
compare farthest-first with a coverage-driven selection using an
independent steering pool (not these validation targets), maintaining
fixed anchors and all-row rational replay. Examine inner-shape and radial
sampling separately, particularly DTLZ6 M10. Retain this experiment as
evidence; do not rerun it simply because documentation changed.
