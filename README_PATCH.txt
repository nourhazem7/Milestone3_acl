Patch for Member 4 (from Member 1) - follow-up vs. unsure
=========================================================
Applies to the CURRENT repo version (integration/ folder). Replace these 3 files:

  integration/pipeline.py   step (c): status "rephrase" (classifier unsure) now ALWAYS asks the user;
                            only status "follow_up" (message names no intent, e.g. "And in 2020?")
                            reuses the cached intent. Also: the ambiguity question says
                            "Which team/circuit/driver do you mean?" depending on the slot.
  integration/stubs.py      the stub returns "follow_up" for entity-only messages (same contract).
  integration/contracts.py  documents the new status value.

Why: the brief (1.a) says "if the best score is below the minimum, or too close to the second-best
intent, ask the user to rephrase instead of guessing". Before this patch, an unsure question that
named any driver/year was answered with the previously cached intent (a guess).

Proof: tests/test_followup_vs_unsure.py = the team's 14 tests run with the REAL nlu/ (Member 1),
"Lewis Hamilton" in tests 1 and 12 (a bare "Hamilton" is ambiguous and now asks, as the brief
requires), the real Ralf Schumacher id (23), plus 2 new checks:
  10b unsure + entity -> rephrase (FAILS on the old pipeline, PASSES with this patch)
  10c "Lotus" (3 teams) -> "Which team do you mean?"
Run from the repo root:  python -m tests.test_followup_vs_unsure
