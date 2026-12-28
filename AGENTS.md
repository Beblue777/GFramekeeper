# Project & Multi-Agent Handoff Rules

## Shared Context
This repository is developed collaboratively by Google Antigravity and OpenAI Codex.

## Before Starting Any Task
1. Read `HANDOFF.md` in the repo root to see the latest status, architectural decisions, and open issues.
2. Run `git log -n 5 --stat` and `git status` to inspect recent edits from the previous agent.

## Before Ending Any Session
1. Run the project's build/test command and note the result.
2. **Do not auto-package:** Never run clean-PC staging, NSIS installer builds, patch ZIP builds, or Xcode ZIP packaging (`scripts/package_release.py`, `scripts/create_patch.py`, `makensis.exe`) unless the user explicitly asks to package.
3. Update `HANDOFF.md` with:
   - **Completed:** What changed and which files were touched
   - **Current State:** Whether the app builds/passes tests right now
   - **Next Step:** Concrete instructions for the next agent
   - **Watchouts:** Known bugs, temporary hacks, or untouched files