# makefile used for testing
#
#
export DATA_FILES := $(PWD)/docs/source/_static/data
all: test_notebooks test_coverage

.PHONY: docs
install:
	python3 -m pip install -U -e .[tests,docs]
	python3 -m bash_kernel.install

test:
	python3 -m pytest -vv $(PWD)/tests

test_notebooks:
	python3 -m pytest -vv --nbval-lax $(PWD)/docs/source
test_coverage:
	python3 -m pytest -vv \
		--cov=$(PWD)/src/tintx --cov-report html:coverage_report \
		--cov-report xml --junitxml report.xml
	python3 -m coverage report

docs:
	python3 -m zensical build --clean

serve-docs:
	python3 -m zensical serve

lint:
	ruff check src tests conftest.py
	ruff format --check src tests conftest.py
	mypy
	cd rust && cargo fmt --check && cargo clippy --all-targets --features python -- -D warnings

test-rust:
	cd rust && cargo test --release
