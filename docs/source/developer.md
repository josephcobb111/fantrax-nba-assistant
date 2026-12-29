# Developer Instructions

Guidance for core developers and AI coding agents (see also `AGENTS.md` at the repository root).

## Local QA & Testing

Run the full unit test suite (including dependency alignment and `flake8` checks):

```bash
pytest
```

If `pytest-cov` is not installed in your environment:

```bash
pytest -o addopts="-vv -ra"
```

Run static type checking and formatting:

```bash
mypy --config-file=pyproject.toml --disable-error-code=import-untyped src/fantrax_nba_assistant --exclude '_git_version\.py|_version\.py|__init__\.py'
isort --profile black --line-length 140 src tests
black --line-length 140 src tests
flake8 src tests
```

## Management of Requirements

Runtime requirements of the project must be added to `requirements.txt`, `conda_recipe/meta.yaml`, and `environment.yml`.
`tests/test_dependencies.py` enforces that all three files stay aligned.

Use [edgetest](https://github.com/capitalone/edgetest) to determine when pins need to change:

```bash
pip install -e ".[dev]"
edgetest -c pyproject.toml
```

## Release Process

Increase the package version using `bumpversion`:

```bash
bumpversion minor
git add --all
git commit -m "Updated +semver: minor"
```

`bumpversion` expects `minor`, `major`, or `patch` as release types and updates `src/fantrax_nba_assistant/_version.py` and `conda_recipe/meta.yaml`.

## PIP Packaging

```bash
conda create -n pip_package python=3.10 -y
conda activate pip_package
python3 -m pip install --upgrade build
python3 -m build
python3 -m pip install --upgrade twine
python3 -m twine upload dist/*
```

## Conda Packaging

See `build_conda.sh`.
