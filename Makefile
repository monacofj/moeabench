# SPDX-License-Identifier: GPL-3.0-or-later
# The existing test.py remains the authoritative test runner.
.PHONY: test-env test test-unit test-integration test-numeric
PUBLISH ?= 1
JOBS ?= auto
export PUBLISH JOBS RUN

test-env:
	bash infra/testing/run.sh build

test:
	bash infra/testing/run.sh basic

test-unit:
	bash infra/testing/run.sh unit

test-integration:
	bash infra/testing/run.sh integration

test-numeric:
	bash infra/testing/run.sh numeric

.PHONY: test-publish
test-publish:
	bash infra/testing/publish.sh "${RUN}"

.PHONY: test-scheduler certify-gt
test-scheduler:
	bash infra/testing/run.sh pilot "${RUN}"

certify-gt:
	bash infra/testing/run.sh gt "${RUN}"
