# SPDX-License-Identifier: GPL-3.0-or-later
# The existing test.py remains the authoritative test runner.
.PHONY: test-env test test-unit test-integration test-numeric
PUBLISH ?= 0
JOBS ?= auto
MEM_FLOOR ?= 2G
export MEM_FLOOR
GT_PLAN ?= dimensional
export PUBLISH JOBS RUN GT_PLAN
# Use the existing local evidence signer when present; no CI secret is needed.
ATTESTATION_KEY ?= $(wildcard $(HOME)/.ssh/moeabench-attestation)
export ATTESTATION_KEY

test-env:
	bash tests/runner/run.sh build

test:
	bash tests/runner/run.sh basic

test-unit:
	bash tests/runner/run.sh unit

test-integration:
	bash tests/runner/run.sh integration

.PHONY: new-numeric-baseline approve-numeric-baseline select-numeric-baseline
new-numeric-baseline:
	python3 tests/runner/numeric_baseline.py new

approve-numeric-baseline:
	python3 tests/runner/numeric_baseline.py approve

select-numeric-baseline:
	python3 tests/runner/numeric_baseline.py select

test-numeric:
ifneq ($(strip $(BASELINE)),)
	python3 tests/runner/numeric_baseline.py test
else
	bash tests/runner/run.sh numeric
endif

.PHONY: test-publish
test-publish:
	python3 tests/runner/export_receipt.py --root . --attempt "${RUN}"

.PHONY: test-scheduler certify-gt
test-scheduler:
	bash tests/runner/run.sh pilot "${RUN}"

certify-gt:
	bash tests/runner/run.sh gt "${RUN}"

.PHONY: certify-numeric certify-performance
export NUMERIC_RUN
.PHONY: test-performance new-performance-baseline
test-performance:
	bash tests/runner/run.sh performance-stability

new-performance-baseline:
	bash tests/runner/run.sh new-performance-baseline

certify-numeric:
	bash tests/runner/run.sh certify-numeric

certify-performance:
	bash tests/runner/run.sh certify-performance

# Explicit remote execution always runs the complete selected scope.
.PHONY: test-ci test-unit-ci test-integration-ci test-numeric-ci certify-numeric-ci certify-performance-ci certify-gt-ci
export NUMERIC_CI_RUN

test-ci:
	bash tests/runner/dispatch.sh basic

test-unit-ci:
	bash tests/runner/dispatch.sh unit

test-integration-ci:
	bash tests/runner/dispatch.sh integration

test-numeric-ci:
	bash tests/runner/dispatch.sh numeric

certify-numeric-ci:
	bash tests/runner/dispatch.sh certify-numeric

certify-performance-ci:
	bash tests/runner/dispatch.sh certify-performance

certify-gt-ci:
	@test "$(GT_PLAN)" = dimensional || { echo "Alternative GT_PLAN values are local-only" >&2; exit 2; }
	bash tests/runner/dispatch.sh gt

.PHONY: qualify-runner
qualify-runner:
	bash tests/runner/qualify.sh

.PHONY: test-scientific test-scientific-ci
test-scientific:
	bash tests/runner/run.sh scientific

test-scientific-ci:
	bash tests/runner/dispatch.sh scientific

.PHONY: test-examples test-examples-ci
test-examples:
	bash tests/runner/run.sh examples

test-examples-ci:
	bash tests/runner/dispatch.sh examples

.PHONY: certify-export
certify-export:
	python3 tests/runner/export_certification.py --root . --attempt "$(RUN)"

.PHONY: qualify-release
DIST ?= dist
export DIST
qualify-release:
	bash tests/runner/run.sh qualify-release

.PHONY: release-export
release-export:
	python3 tests/runner/export_release_evidence.py --root . --numeric "$(NUMERIC_ATTEMPT)" --performance "$(PERFORMANCE_ATTEMPT)" --distribution "$(DISTRIBUTION_ATTEMPT)"

# Regenerate documentation figures locally; no verification or publication.
.PHONY: userguide
userguide:
	python3 scripts/generate_userguide.py

.PHONY: clean
clean:
	python3 tests/runner/clean.py
