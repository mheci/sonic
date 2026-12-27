---
name: code-review
description: Two-axis code review comparing a git worktree diff against both the originating specification and repository engineering standards.
version: 1.0.0
tags:
  - review
  - git
  - quality
---

# Two-Axis Code Review

Review changes since a target base (`main`, merge-base, or explicit commit) along two independent axes before approving or merging a worktree branch.

## Workflow

1. Compute the merge-base and inspect `git status` plus `git diff <base>...HEAD` inside the active worktree.
2. Evaluate **Spec Conformance**:
   - Every requested deliverable, public API, CLI flag, or schema field exists and matches documented behavior.
   - Edge cases, invalid inputs, and resource bounds return explicit typed errors rather than panicking or silently falling back.
   - Tests exercise real behavior rather than tautological mocks.
3. Evaluate **Engineering Standards**:
   - Zero diagnostic-suppression attributes (`#[allow(...)]`, `@ts-ignore`, `# noqa`, `-Wno-*`) or weakened checker configs.
   - Clear module boundaries with minimal public surface area and no leaked secrets, `.env` values, or untracked build artifacts.
   - Formatting, static analysis, and unit tests pass cleanly.
4. Report findings ordered by severity (`blocking`, `important`, `nit`) with exact file paths and line ranges.
