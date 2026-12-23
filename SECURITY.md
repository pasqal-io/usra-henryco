# Security policy

## Reporting a vulnerability

Please report security vulnerabilities by email to **fwudarski@usra.edu**, not in a public GitHub issue or pull request.

Include a description of the problem, the steps or code that reproduce it, the affected version (`hqcrc.__version__`) and its possible impact. We will acknowledge the report, investigate it, and tell you what we plan to do. Please give us reasonable time to publish a fix before disclosing the problem.

## Supported versions

`hqcrc` is research software. Security fixes are made on the latest release only.

| Version | Supported |
|---|---|
| 0.1.x | yes |

## Using hqcrc safely

- **Credentials.** Pasqal Cloud credentials (`PROJECT_ID`, `USERNAME`, `PASSWORD`) belong in a local `.env` file or in your environment. Never commit them: `.env` is listed in `.gitignore`, and `.env.example` holds only placeholders. If a credential has been committed or shared, change the password with Pasqal Cloud at once; deleting the file does not remove it from the Git history.
- **Pickle files.** Checkpoint files (`*.pkl` in a checkpoint folder) and `outcome_fit.pkl` are Python pickles, and loading a pickle can run arbitrary code. Load only pickle files that you created yourself, or that come from a source you trust.
- **QPU jobs are billed.** `scripts/run_hqcrc.py` submits nothing to the QPU without `--confirm-qpu`. Run it with `--dry-run` first to see how many jobs and shots a run will submit.
