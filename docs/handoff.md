# Handoff (2026-11-28): cloud session → your laptop

Read this first in the new session, then `CLAUDE.md`, `docs/rules.md`, `goal.md`, and the last ~15 rows of `docs/iteration-log.md`.

## Where things stand
- **Stage 1** (perception + memory): test MNIST 94.7 / FGT 0.7, Fashion 81.5 / 7.6. Open MUSTs: MNIST few-shot (43.6 test vs 70) and old-class drop (< 2). Relearning is the active problem (round 4).
- **Stage 2** (prediction): all four criteria pass on test with the continuous stream (S2-F2: online 0.924, retention 0.863, violation 0.951, completion5 0.860). Formally done once stage 1 passes.
- **Stage 3** (structure): number sense, transitive inference, list linking, same/different, **schema assimilation** (S3-5, adopted).
- Rules added this session (all in `docs/rules.md`): copy the function, not the limitation; dormant, not rejected (+ combination round); comparisons always old vs new, labelled; human comparison (two questions, `docs/human-signatures.md`); Marr's levels (problem strictly, algorithm closely, implementation freely).

## Round 4 (relearning) so far
| Finding | Row |
|---|---|
| Relearning lowers accuracy because homeostatic excitability drifts while awake | R4-diag, R4-diag2 |
| **SHY sleep** (`ie_sleep=down`): first real savings (Fashion 73.5 → 91.0), MNIST FEW5 41.2 → 69.6 (val, 3 seeds); cost: old-class drop 5.5 / 3.7 | R4-2, R4-4 → **candidate** |
| Sleep vs wake: SPARC's sleep harmed a just-relearned memory (opposite of humans) | R4-5 |
| Cause: sleep's IT merging compresses the freshly relearned units | R4-diag3 (`tools/sleepdiag.py`) |
| **merge_protect=used**: sleep loss gone (sleep − immediate −4.0 → +1.0); a day awake still beats sleep | R4-7 → **candidate** |
| Dormant (kept, flag off): early LTP, outcome-error writes, recency-first replay, slow excitability recovery, spacing has no effect | R4-3, R4-4, R4-6 |

## Next steps, in order (state as of the last commit: see the last rows of docs/iteration-log.md; a row ending in "running" means its run list is in progress)
1. ~~Finish R4-7~~ done in the cloud: 'used' beats 'new' (Fashion s1: sleep − immediate +0.5 vs −1.5), so use `merge_protect=used`.
2. R4-8 **run on the laptop**: ACC F 83.5 / M 96.3, old-class drop F 4.6 / M 4.9 fails; its "sleep > wake" was a task confound (R4-8b, task fixed with `bench.py --sav_task 1`); clean 2×2 with current-code baselines = **R4-8c, done**: SHY carries savings, merge protection fixes sleep loss alone but adds little on top of SHY; both stay candidates. Old-class drop cause: R4-diag4 (SHY suppresses old units for good). Current defaults already miss the old-drop MUST on val (MNIST 2.3). R4-9 **done**: `ie_recall=False` (excitability biases allocation, not recall) fixes the SHY old drop (M 5.4 → 2.3, F 3.5 → 1.9) and gives the first sleep > wake (Fashion RC+both +3.7, 3/3 seeds), but takes away SHY's few-shot gain (M FEW5 70.4 → 45.2: that gain was the recall bias) → candidate. **Next: R4-10**, win few-shot back without the recall bias. Note: match tracking *already* recruits fresh units for a new labelled class (7–9 for the shots, R4-diag5), so the gap is at recall: a handful of fresh units is outvoted by old units in the k-winner code. Candidate brain routes: the hippocampal fast path carrying new categories (complementary learning systems, research/03) given more weight for classes with few examples, or binding all shots' views to the fresh units (trace rule). Diagnose first with `tools/fewdiag.py` (winners' new-unit share, FEW5 from the hippocampal vs IT path), then test with `ie_recall=False` + SHY + merge_protect, to win few-shot back without the recall bias; target FEW5 ≥ SHY's 70 on MNIST with old drop < 2. Original plan: **R4-8: 2×2 SHY × merge_protect** (the two candidates may be partners: SHY fixes relearning, merge_protect fixes sleep). Arms: neither (exists), SHY only (exists: `r4_iedown`, `r4_5_sw_shy`), protect only (R4-7), **both** (to run): `--set ie_sleep=down merge_protect=used`, `--only main,few,life,sleepwake`, val, Fashion seeds 0–2 + MNIST seeds 0–2. Judge with old vs new tables and the two human questions. Target: savings, sleep ≥ immediate, old-class drop < 2.
3. **Old-class drop under SHY** (the blocker for adopting SHY): diagnose like R4-diag3. On a copy after few-shot learning, compare excitability (`r`, `r_eff`) of old- vs new-class units and which units win old-class test images.
4. **Fair re-test of early LTP** (dormant) with its partner: lock in only what the hippocampus replays in sleep (selective capture), not every change.
5. **Numba conversion of the inner loop** (`docs/todo.md`, "Faster code, same results"): convert `_learn_view` hot parts and V1 encode per view; **exact-match check** of every number in a results JSON before/after (the way shared training was checked: `--only main,few,space --quick` MNIST seed 0). Time it with no other runs going.
6. **Combination round** R4-11 **done**: package = SHY + merge_protect=used + ie_recall=False (mt_reset dormant); **R4-12 test confirmation running** (runs/r4_12.txt); if no MUST regresses on test, make the package the default (flag defaults in sparc.py) and log it. Original plan (R4-11): candidates SHY, merge_protect=used, ie_recall=False, mt_reset (R4-10) all on, then leave-one-out; decide adoption from it. Note R4-diag6: readout cannot reach FEW5 ≥ 70 with old drop < 2; R4-10's allocation fix gives < 1 pt, so MNIST few-shot needs a better representation of a new class from 5 shots (It 5: even V1-space nearest-class-mean reaches only 58 %) — candidate direction after R4-11. Compare only runs from one machine (docs/rules.md).
7. Queue after that: `research/10-experiment-backlog.md` (P1 delayed relearning check, P2 context inference for stage 1, P3 adaptive teacher vs curious learner, BTSP one-shot binding, hippocampal behavioural tagging, ...).
8. Paper (user's question, 2026-11-28): estimate 3–6 weeks to a preprint / workshop paper (claim: one local-learning system with continual learning, relearning and relational transfer with human-like signatures; scaling as future work). Not started; user declined a published-work section in ARCHITECTURE.md for now.

## How to run on the laptop (Windows)
- Set up on 2026-11-28: project venv `.venv` (numpy, numba, scipy; numba needs scipy for `np.dot`), all three datasets cached, checks pass (B4 0.8118, SPARC quick 0.9422). Always run through `.\.venv\Scripts\python.exe` (`CLAUDE.md`; steps in `docs/todo.md`, "Moving to your own PC").
- Parallel runs: `.\.venv\Scripts\python.exe tools/run_list.py runs/<list>.txt -j <n>` (no xargs needed; one thread per job; retries once). Laptop: 8 physical / 16 logical cores, 14 GB RAM; 8 at once fits (≈ 0.3 GB each); a full `main,few,life,sleepwake` run takes ≈ 45–50 min here, 18 runs ≈ 1 h 50 min at `-j 8`.
- Smoke: `python bench.py --model sparc --data mnist --seed 0 --split val --quick` → ACC ≈ 0.94.
- Full `--only main,few,life,sleepwake` run ≈ 13–15 min per run on one core (cloud, 4 in parallel).
- Commit on the working branch; fast-forward `main` when a task is complete; never force-push `main`.
