---
name: merge-pr
description: Merge a reviewed pull request of this repository with milestone and maintainer comment. Use when the maintainer approves merging a PR.
---

Merge PR `$ARGUMENTS`. The maintainer's approval covers this PR and the comment they saw; if either has changed since, ask again.

1. Check `gh pr checks`: tests on HA stable, lint and validate pass. Read the HA dev test job separately, since its failure does not fail the run. Type Check fails on errors that predate the PR; new ones block.
2. Set the milestone to the next release: the open one matching the base branch.
3. Post the approved comment. The maintainer's own PRs get none.
4. Merge with a merge commit, leaving a history that reads well later: commits that make sense on their own, grouped by PR. Being behind the base is not by itself a reason to rebase. Rebase (`gh pr update-branch --rebase`, then wait for the checks again) when it makes the graph easier to follow, such as a branch that carries merges from its base or forked many merges ago. Never rebase `develop` or `main`. If the rebase conflicts or the branch is not writable, ask: requesting the author to rebase is the usual way.
5. Watch the CI run on the base branch until it finishes; report any job that was passing before and is not now.
6. `scripts/pr-env.sh down`, then report with links, including issues the merge closed or should close.

## Changing a contributor's PR

Ask the author by default. When the maintainer wants to change it: push to the PR branch if it is writable. Otherwise take its commits to a feature branch, keeping their authorship, rebase, add the changes and open a new PR; close the original with thanks and a link, as it will not show as merged.

## Branch flow

| Change | Goes to | Tag there |
|---|---|---|
| Features and fixes | `develop` | `X.Y.Z-betaN` |
| Urgent fix for the released version | `main`, plus a separate PR to `develop` if it applies | `X.Y.Z` |
| Release | `develop` into `main` | `X.Y.Z` |

Every merge is a merge commit.
