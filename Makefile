# SPDX-License-Identifier: GPL-3.0-or-later
# The existing test.py remains the authoritative test runner.
.PHONY: test-env test test-unit test-integration test-numeric
PUBLISH ?= 1
JOBS ?= auto
export PUBLISH JOBS RUN

test-env:
	bash tests/runner/run.sh build

test:
	bash tests/runner/run.sh basic

test-unit:
	bash tests/runner/run.sh unit

test-integration:
	bash tests/runner/run.sh integration

test-numeric:
	bash tests/runner/run.sh numeric

.PHONY: test-publish
test-publish:
	bash tests/runner/publish.sh "${RUN}"

.PHONY: test-scheduler certify-gt
test-scheduler:
	bash tests/runner/run.sh pilot "${RUN}"

certify-gt:
	bash tests/runner/run.sh gt "${RUN}"

.PHONY: certify-numeric certify-performance
export NUMERIC_RUN
certify-numeric:
	bash tests/runner/run.sh certify-numeric

certify-performance:
	bash tests/runner/run.sh certify-performance
