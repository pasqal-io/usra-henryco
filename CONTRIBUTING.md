# Contributing to hqcrc

Thank you for your interest in HENRYCO. Bug reports, questions, documentation fixes and code contributions are welcome. By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

You need Python 3.11 or 3.12 and [Poetry](https://python-poetry.org/docs/#installation). Continuous integration runs on Python 3.11.

```bash
git clone https://github.com/pasqal-io/usra-henryco.git
cd usra-henryco
poetry install
```

`poetry install` installs the package in editable mode with its runtime dependencies and the development tools: pytest, pytest-cov, pre-commit, pandas and others.

## Running the tests

```bash
poetry run pytest ./tests                               # the whole suite
poetry run pytest tests/hqcrc_test.py -v                # one file
poetry run pytest ./tests --cov=hqcrc --cov=scripts     # with coverage, as in CI
poetry run python examples/quickstart.py                # the quickstart, also run in CI
```

The suite needs no Pasqal Cloud credentials. One test fetches the Fresnel device specification from Pasqal Cloud and therefore needs network access; the cloud loops are otherwise tested with fakes.

## Formatting and lint

All formatting and lint checks run through [pre-commit](https://pre-commit.com): black and isort (line length 99), flake8 with the bugbear, comprehensions, simplify, builtins, return and docstrings plugins, pyupgrade, autoflake and a few file checks.

```bash
poetry run pre-commit run --all-files         # every hook on every tracked file
poetry run pre-commit run --files path/to/file.py
poetry run pre-commit install                 # optional: run the hooks on every commit
```

The first run downloads the hook environments. Run formatters through pre-commit rather than on a whole folder, so that they see the same files and settings as CI.

## Conventions

- **Pydantic models.** The classes in `hqcrc/` are Pydantic `BaseModel`s with `arbitrary_types_allowed`. Several of them finish their set-up in `__init__` or `model_post_init` after calling the parent constructor. Follow this pattern for new classes instead of adding dataclasses.
- **Random numbers.** Constructors (`HQCRC`, `LayerPulse`, `CircuitComposer`) call `np.random.seed(seed)` and then draw their random matrices from NumPy's global generator. The matrices therefore depend on the order in which objects are built and draws are made. Do not reorder code that draws random numbers, or saved runs and tests stop reproducing. A change that alters numerical results must say so in its pull request.
- **Imports.** Use absolute imports, for example `from hqcrc.measurement.strategies import compute_measurement_vector`.
- **Docstrings.** Google style, checked by flake8-docstrings. Public modules, classes and functions need one. Add type hints to new code.
- **Errors and logging.** Raise `ValueError` for invalid configuration. Use `logging.getLogger(__name__)` for log messages and `warnings.warn` for configuration or deprecation notices.
- **Tests.** Put the tests of `hqcrc/<package>/<module>.py` in `tests/<module>_test.py`. Tests must not need credentials or write outside a temporary folder: tests that drive the cloud loops must call `monkeypatch.chdir(tmp_path)`, because the batch log is written to `Hyperparameters.path`, which defaults to the working directory.
- **Credentials.** Never commit `.env` or any Pasqal Cloud credentials.

## Pull requests

1. Open an issue first for larger changes, so the approach can be discussed.
2. Create a branch from `main`.
3. Make your change with tests. Update the [README](README.md) or [scripts/README.md](scripts/README.md) if behaviour or options change, and add an entry under "Unreleased" in [CHANGELOG.md](CHANGELOG.md).
4. Check that `poetry run pytest ./tests` and `poetry run pre-commit run --all-files` pass.
5. Open a pull request against `main` on GitHub and fill in the template. CI runs the lint, the tests, the quickstart and a check of the tracked files.

## Reporting a bug

Open a GitHub issue with the bug report template. A good report contains:

- what you ran: the smallest script or config that shows the problem, with the command line;
- what you expected and what happened, with the full traceback or log;
- the `hqcrc` version (`python -c "import hqcrc; print(hqcrc.__version__)"`), the Python version and the operating system;
- the backend (`qutip`, `sv` or `cloud`), and for cloud runs the device and whether it ran on the emulator or the QPU.

Remove credentials, project IDs and batch or job IDs you do not want to share before posting.

Report security vulnerabilities privately, as described in [SECURITY.md](SECURITY.md), not in a public issue.
