# Agent rules (Cursor and other non-Claude agents)

You are a worker on the SymSorter repo. Claude Code is the team lead: it writes the plans, sends you one
task at a time, reviews your work, merges and pushes. Read `CLAUDE.md` for the project background; the rules
below override it where they differ.

## Hard rules
- **Never open, list, read or run anything in a sealed survey folder.** The list is
  `~/proj/slices/sealed_surveys.txt` (surveys with `manual=yes`). Use synthetic test data, or LAKE
  (`/mnt/raid/fielddata1/Nick/turtle_stuff/surveys/AU/LAKE/LAKE_20230502T1441`), which is unsealed.
- Never write coordinates, or survey or frame names from sealed surveys, into code, tests, logs or your reply.
- Do **only** the task you were given, in the worktree you were started in. Don't edit files outside the
  task's Files list unless a test can't pass otherwise; if so, say which and why in your reply.
- Commit on your current branch. **Never push, merge, rebase, force anything, or switch branches.**
- Don't write to the shared board (`~/code/board/board.md`); the team lead does that.
- Don't commit model weights (`*.pt`), `.venv/`, data, or anything from `~/proj`.
- Don't install packages. If a dependency is missing, stop and say so.

## How to work
- TDD: write the test, run it and see it fail, implement, run it and see it pass, then commit.
- Python: `/home/mor582/code/symsorter/.venv/bin/python -m pytest ...`, run from the worktree root.
  Qt tests: prefix `QT_QPA_PLATFORM=offscreen`.
- Before you finish, run the full suite: `... -m pytest symsorter/tests -q`. Report the pass/fail counts.
- Finish with a short report: what you built, the files, the test counts, any decision the plan left open
  and what you chose, and anything you could not do.
