# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- README: arXiv badge and BibTeX citation of the accompanying paper, [arXiv:2612.39327](https://arxiv.org/abs/2612.39327).
- `CITATION.cff`: the paper is now the preferred citation.

## [0.1.0] - 2026-12-23

Initial public release.

### Added

- `hqcrc` package: the `HQCRC` model and its `Hyperparameters`, pulse layers compiled into Pulser sequences, measurement protocols and ten read-out strategies, a leaky echo-state reservoir with a ridge-regression read-out, autoregressive forecasting and valid-prediction-time scoring.
- Backends: QuTiP and emu-sv locally, and Pasqal Cloud (the EMU_MPS emulator or the Fresnel QPU) with batched submission, retries of read requests, a batch log, and checkpoint and resume.
- Command-line tools in `scripts/`: single runs from YAML or JSON configs, sweep generation and aggregation, and inspection of interrupted cloud runs.
- Base configurations for the Lorenz-63, double-scroll, Mackey-Glass and NARMA-10 benchmarks, a QPU template and an example sweep.
- Documentation, a runnable quickstart in `examples/`, and contribution, conduct, security and citation files.
