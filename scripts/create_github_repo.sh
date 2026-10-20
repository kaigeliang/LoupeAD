#!/usr/bin/env bash
# Creates ONE new private repository for the user's explicit P2 request.
# Requires an already-authorized GitHub CLI session; never embeds a token.
# Fresh-start only: refuses an existing local Git repo or remote repo.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OWNER="kaigeliang"
NAME="aiaa3201-few-shot-anomaly-detection"
REPO="$OWNER/$NAME"
DESCRIPTION="AIAA3201 P2: evidence-first research on few-shot industrial visual anomaly detection"
cd "$ROOT"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
command -v git >/dev/null 2>&1 || die 'git is not installed.'
command -v gh >/dev/null 2>&1 || die 'GitHub CLI (gh) is required in this environment.'
[[ -f AGENTS.md && -f docs/RESEARCH_SCOPE.md ]] || die 'Run this from the intact research starter package.'

# Never accidentally initialize inside another project or overwrite existing work.
if git rev-parse --show-toplevel >/dev/null 2>&1; then
  die 'This directory is already in a Git worktree. Inspect it manually; no files or remotes were changed.'
fi
[[ ! -e .git ]] || die 'A .git path already exists; inspect it manually.'

gh auth status --hostname github.com >/dev/null 2>&1 || die 'An authorized GitHub CLI session is required. Sign in locally; do not paste tokens into chat.'
LOGIN="$(gh api --hostname github.com user --jq '.login')"
[[ "$LOGIN" == "$OWNER" ]] || die "Active GitHub account is $LOGIN, not $OWNER. No remote action taken."

# Non-empty preconfigured identities only; never change global user identity.
git var GIT_AUTHOR_IDENT >/dev/null 2>&1 || die 'Configure your Git author identity locally before running this script.'
git var GIT_COMMITTER_IDENT >/dev/null 2>&1 || die 'Configure your Git committer identity locally before running this script.'

# A failed existence check is NOT treated as authorization. The create operation below
# is atomic and must itself succeed. It never reuses or overwrites an existing remote.
if gh repo view "$REPO" --json nameWithOwner --jq '.nameWithOwner' >/dev/null 2>&1; then
  die "Remote $REPO already exists. Inspect it; this script will not reuse or overwrite it."
fi

trap 'printf "Initialization stopped. A local or empty remote repository may now exist; inspect before retrying. No deletion or force-push was attempted.\n" >&2' ERR

git init --initial-branch=main .
git add -- README.md AGENTS.md TASKPLAN.md .gitignore docs research scripts/create_github_repo.sh
git commit -m 'docs: define evidence-first P2 research scope and Codex handoff'

# Explicit --private; no visibility change and no force push.
gh repo create "$REPO" --private --description "$DESCRIPTION" --source=. --remote=origin --push

# The new remote must exist and be private before publishing a second branch.
ACTUAL="$(gh repo view "$REPO" --json nameWithOwner,isPrivate --jq '.nameWithOwner + " " + (.isPrivate | tostring)')"
[[ "$ACTUAL" == "$REPO true" ]] || die "Unexpected repository identity/visibility: $ACTUAL"
git switch -c dev
git push --set-upstream origin dev

echo 'Verified remote metadata:'
gh repo view "$REPO" --json nameWithOwner,isPrivate,url,defaultBranchRef
echo 'Verified remote heads:'
git ls-remote --heads origin main dev
echo 'Next: update TASKPLAN R01 and DECISIONS with the actual URL/SHA, then create research/literature-audit.'
