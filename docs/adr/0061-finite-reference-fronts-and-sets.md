<!--
SPDX-License-Identifier: GPL-3.0-or-later
-->

# ADR 0061: Finite reference fronts and sets

## Status

Accepted direction by maintainer, 2026-12-06 (#214); revised with maintainer authorization to remove legacy public GT interfaces before 1.0.0.

## Contract

Ground Truth (GT) denotes mathematical truth. PF and PS denote the
mathematical Pareto front and set. RF and RS denote finite objective and
decision references, respectively. A sample need not completely represent
the mathematical object. Quality diagnostics are not certificates.

Only evaluation is mandatory for a custom MOP. Implementing ps() is
strongly recommended, not required. The inherited pf() evaluates ps();
a custom objective-only pf() remains supported. Missing ps() raises
NotImplementedError with an explanatory message. Neither method persists
or calibrates a reference.

Calibration retains actual aligned decision rows when using the inherited
pf() contract or its native DPF3 delegation. Independent pf overrides
remain objective-only rather than attempting to match separately generated
samples. External objective-only references remain valid; explicit
source_rs requires source_rf and verified
row-wise evaluation agreement. Empirical search retains available aligned
variables. No inversion of objective points is implied.

mop.rf and mop.rs are defensive snapshots of a calibrated reference;
mop.rs.available is false and points is None if witnesses are absent.
assess_rf is the public assessment method and uses retained aligned decisions for
ordinary assessment of the installed RF. Explicit samples never inherit
unrelated witnesses, and opt-in local descent retains explicit witness
requirements. The legacy public assess_gt, calibrated_gt, source_gt, show_gt and
topology gt argument are removed; use assess_rf(), rf.points, source_rf,
show_rf and rf respectively. This supersedes earlier public terminology
contracts, including ADRs 0039, 0057 and 0059, without changing their
numerical or scientific requirements. Existing sidecar
fields retain their meanings; optional rs_reference stores aligned rows.
Adaptive checkpoints preserve aligned rows and digests (v2; v1
checkpoints are not resumed across the implementation change). Experiment
configuration serialization retains calibrated reference attributes. RF.history
exposes defensive copies of completed adaptive rounds when available.

The numerical and mathematical generators, fixed budgets, frozen
evidence, scientific acceptance rules and metric contracts are unchanged.
No new scientific certificate is conferred.
