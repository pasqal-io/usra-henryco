#!/usr/bin/env bash
# Guard for the public tree.
#
# Exits non-zero, naming each offending path, if:
#   1. a tracked path is private or was deleted from the public library;
#   2. a tracked Python file imports a private package
#      (paper_tools, hqcrc_analysis, legacy_flows);
#   3. a cluster-only path is tracked and the branch being checked is not `cluster`.
#
# The branch being checked is, in order of precedence:
#   - GITHUB_BASE_REF (the target branch of a pull request);
#   - GITHUB_REF_NAME (the pushed branch);
#   - the locally checked-out branch.
#
# Usage: bash ci/check_public_tree.sh
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

if [[ -n "${GITHUB_BASE_REF:-}" ]]; then
    branch="${GITHUB_BASE_REF}"
    branch_source="pull request target (GITHUB_BASE_REF)"
elif [[ -n "${GITHUB_REF_NAME:-}" ]]; then
    branch="${GITHUB_REF_NAME}"
    branch_source="pushed branch (GITHUB_REF_NAME)"
else
    branch="$(git rev-parse --abbrev-ref HEAD)"
    branch_source="local branch"
fi

# Private folders (untracked, stay on disk only).
private_dirs=(
    "paper/"
    "paper_tools/"
    "hqcrc_analysis/"
    "legacy_flows/"
    "notebooks/"
    "analysis_out/"
    "docs/"
    ".audit/"
    "results/"
    "figures/"
    "scripts/generated/"
    "backup/"
    "release_plan/"
    "tests/paper_tools_tests/"
    "tests/analysis/"
    "tests/legacy_flows_tests/"
)

# Private files.
private_files=(
    "AUDIT.md"
    "TODO.md"
    "ARCHITECTURE.md"
    "repo_map.md"
    "OPEN_SOURCE_AUDIT.md"
    "CLAUDE.md"
    "CLAUDE.local.md"
    "scripts/run_all.py"
    ".env"
)

# Deleted from the public library.
deleted_dirs=(
    "k8s/"
)
deleted_files=(
    ".gitlab-ci.yml"
    "Dockerfile"
    ".dockerignore"
    "scripts/configs/cpu_pod.yaml"
    "scripts/configs/sweep_nrp.yml"
    "scripts/configs/sweep_lorenz_k8s.yaml"
    "hqcrc/circuit/registers.py"
    "tests/example_test.py"
)

# The only files allowed in scripts/configs/.
public_configs=(
    "scripts/configs/base_doublescroll.yaml"
    "scripts/configs/base_lorenz.yaml"
    "scripts/configs/base_lorenz_qpu.yaml"
    "scripts/configs/base_mackey_glass.yaml"
    "scripts/configs/base_narma.yaml"
    "scripts/configs/example_sweep_4Q.yaml"
)

# Allowed only on the `cluster` branch.
cluster_files=(
    "scripts/slurm_array.sh"
    "scripts/resubmit_missing.sh"
    "scripts/README_cluster.md"
)

private_packages="paper_tools|hqcrc_analysis|legacy_flows"
import_re="^[[:space:]]*(from[[:space:]]+(${private_packages})([.[:space:]]|$)"
import_re+="|import[[:space:]]+([^#]*[,[:space:]])?(${private_packages})([.,[:space:]]|$))"
import_re+="|import_module\\([\"'](${private_packages})([.\"'])"

failures=0

report() {
    printf 'ERROR: %s: %s\n' "$1" "$2" >&2
    failures=$((failures + 1))
}

in_list() {
    local needle="$1"
    shift
    local item
    for item in "$@"; do
        if [[ "${needle}" == "${item}" ]]; then
            return 0
        fi
    done
    return 1
}

has_prefix() {
    local path="$1"
    shift
    local prefix
    for prefix in "$@"; do
        if [[ "${path}" == "${prefix}"* ]]; then
            return 0
        fi
    done
    return 1
}

# 1 and 3: tracked paths.
while IFS= read -r -d '' path; do
    if has_prefix "${path}" "${private_dirs[@]}" || in_list "${path}" "${private_files[@]}"; then
        report "private path is tracked" "${path}"
    elif has_prefix "${path}" "${deleted_dirs[@]}" || in_list "${path}" "${deleted_files[@]}"; then
        report "deleted path is tracked" "${path}"
    elif [[ "${path}" == scripts/configs/* ]] && ! in_list "${path}" "${public_configs[@]}"; then
        report "private config is tracked" "${path}"
    elif in_list "${path}" "${cluster_files[@]}" && [[ "${branch}" != "cluster" ]]; then
        report "cluster-only path is tracked on branch '${branch}'" "${path}"
    fi
done < <(git ls-files -z)

# 2: imports of private packages in tracked Python files.
while IFS= read -r -d '' path; do
    if [[ ! -f "${path}" ]]; then
        continue
    fi
    while IFS= read -r match; do
        report "imports a private package" "${path}:${match}"
    done < <(grep -nE "${import_re}" -- "${path}" || true)
done < <(git ls-files -z -- '*.py')

if ((failures > 0)); then
    printf '\ncheck_public_tree: %d problem(s) found (branch %s, from the %s).\n' \
        "${failures}" "${branch}" "${branch_source}" >&2
    exit 1
fi

printf 'check_public_tree: OK (branch %s, from the %s).\n' "${branch}" "${branch_source}"
