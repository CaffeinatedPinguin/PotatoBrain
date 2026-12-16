# I1c continuation: self-directed adaptation, new problem and stepwise component ablation (`val`, not citable)

This document is a new section for the I1 continuation: registered stages 4-6 of
[i1-protocol.md](i1-protocol.md), run on the **self-acquired** variant, plus a stepwise component
ladder. Stages 1-3 and I1b results there are unchanged and are not edited. Only `val` is used;
`test` is refused by both the functions and the CLI.

## Question and relation to existing experiments

Question: does one resident in one uninterrupted life show **self-directed, cumulative** development
of ability (not a count of mechanisms): does it adapt to a partial rule change while keeping valid
knowledge, solve a next new problem better than a fresh individual given equal new experiences, and
what does each component add to the experiences needed at later stages?

Existing work is one mechanism at a time: `docs/experiments/i1-protocol.md` (stages 1-3 pilot and
I1b self-acquisition/C-conjunction/interaction) already registers stages 4-6 but did not run them;
`docs/experiments/screening-latent-cause.md` tests latent-cause memory alone; `screening-e5a4.md`
tests value of information alone; `screening-successor-features.md` / `screening-sf-*.md` test SF
on the separate N1 needs world. I1c is the first run of stages 5-6 inside the same `Resident` object,
with stepwise ablations, full-life cost (CPU mean/p95/p99/max, state bytes), save/restore continuity
and a cumulative marginal table.

### Sources actually read (2026-12-15)

- Value of information, [Wikipedia](https://en.wikipedia.org/wiki/Value_of_information): "Value of
  information (VOI or VoI) is the amount a decision maker would be willing to pay for information
  prior to making a decision"; it cites Howard (1966), "Information Value Theory", IEEE Transactions
  on Systems Science and Cybernetics 2(1):22-26, doi:10.1109/TSSC.1966.300074 (original paper not
  read). This supports the VOI component as an existing cost-aware choice of probes.
- McClelland, McNaughton, O'Reilly (1995), abstract read via
  [NCBI E-utilities PMID 7624455](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=7624455&retmode=text&rettype=abstract):
  models "discover the structure in ensembles of items if learning of each item is gradual and
  interleaved with learning about other items"; the hippocampal system "permits rapid learning of
  new items without disrupting this structure". This motivates measuring retention and interference
  in one uninterrupted stream; it is not claimed as a tested mechanism here.

## Selected mechanism, environment and component ladder

One mechanism: the existing `Resident` object (`lab/i1_life.py`) runs stages 1-6 without reset and
acquires all experiences itself through its `SelfAcquirer` observed-memory policy (stages 1 and 6)
or its own planner operations (stages 2 and 5); no delivered pair stream is given to any i1c
variant. Stage 5 uses the registered `CHANGED=2` partial rule change (`lab/i1_env.py`, existing
`target_tasks`) and stage 6 the existing detour family (`new_problem_world`/`new_problem_tasks`).
Stage 4 reuses the frozen C-conjunction/C-interaction probe unchanged.

Component ladder (one component added at a time; every component enters through the existing
resident interface, no algorithm copy):

| Variant | Components | Transition memory | VOI |
|---|---|---|---|
| `base` | none (memory + planning) | `ModelAgent` | `NeverAgent` |
| `base_voi` | `voi` | `ModelAgent` | `LearnedVoiAgent` |
| `base_voi_latent` | `voi`, `latent_cause` | `LatentCauseAgent` (`lab/skill_latent.py`) | `LearnedVoiAgent` |
| `base_voi_latent_consequence` | `voi`, `latent_cause`, `consequence` | `LatentCauseAgent` | `ModelVoiAgent` (`ConsequenceModel`, `lab/e5a_voi.py`) |
| `belief` | `voi`, `belief` | `BeliefAgent` (`lab/skill_belief.py`) | `LearnedVoiAgent` |
| `current` | `context`, `voi` | `TrackedContext` (our current solution, strong control) | `LearnedVoiAgent` |
| `random` | floor | `RandomI0` | `RandomVoi` |
| `ceiling` | marked oracle ceiling | `TrueRules` | `PrivilegedVoiAgent` |

`lab/skill_sf_i0.py` is **absent in this base**, so the known-feature SF component is not attached
and `sf` stays a reserved name that raises `ValueError`; the existing `lab/skill_sf.py` is for the
separate N1 needs world and is not copied or adapted here. `discovered_skills` also stays reserved.
The consequence model is the existing learned probe-observation model (`ConsequenceModel` via
`ModelVoiAgent`), not a new implementation.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: first measurement of stages 5-6 in one self-acquired I1 life and of whether each existing component (VOI, latent-cause memory, consequence model) adds to later adaptation/new-problem experiences. Small `val` pilot 5 worlds x 3 seeds x 8 variants = 120 lives; worth the low compute; not an architecture decision. |
| 1 | Claim: only this controlled 8-bit transition + 2-object/4-channel VOI family on `val`, stages 1-6 of one resident; no claim about `test`, general intelligence, or new algorithms. SF known-feature component is not claimed because its I1 file is absent. |
| 2 | Shortcuts/leakage: resident receives observed items, public VOI observations/costs, chosen/last op and task reward only; stage 5-6 observations are chosen by the resident's own policy; no rules, reliabilities, changed-rule list, stage label or oracle reach it. Probes are held-out pairs disjoint from the stage-1 knowledge stream; detour tasks are separate; `test` refused. Only marked `ceiling` uses `TrueRules`/`PrivilegedVoiAgent`; stage 5 updates its marked true-rules environment to the changed world (marked ceiling). |
| 3 | Controls: ladder ablation (resident without each preceding component), `belief` and `current` existing strong controls, random floor, planning-from-zero `scratch` on held-out tasks, fresh individual given the same changed-world observations in stage 5, fresh individual given equal new detour experiences in stage 6, marked `ceiling`. |
| 4 | Discriminating difficulty: stage 5 has unchanged and changed held-out pairs and both thresholds at 0.8; stage 6 has a new detour family and fresh/scratch/ceiling controls; ceiling solves all tasks; floor controls are expected weak; any gap < 0.2 is called inconclusive. |
| 5 | Fair comparison: same worlds, seeds, streams, task slices, episode pool, action/ticks budgets and C_TASKS; all variants are self-acquired; fresh controls receive the same observations/experiences as the resident; experiences, updates, predictions, replays, CPU, state bytes and transition/VOI memory are reported apart; shared-host CPU is not citable. |
| 6 | Generalization: held-out stage-1 pairs, held-out stage-2 tasks, held-out stage-3 episodes, disjoint C task slices, changed-world target tasks and probes, and a new detour task family outside practice; only `val`, never `test`. |
| 7 | Outcomes/uncertainty: per-world-seed rows and per-seed medians, per-world min..max ranges for stage 5/6 experiences and accuracy, recovery experiences `n/a` when not reached within budget, curves, timeouts/abandoned; differences < 0.2 inconclusive; 5 worlds, 8 stage-5 tasks, 4 stage-6 tasks are small and flagged; CPU on a shared host not citable. |
| 8 | Lifelong/cost: one `Resident` object through stages 1-6 without reset (tested); CPU distribution over timed resident operations (mean/p95/p99/max, nearest-rank), state size in bytes, save/restore round-trip continuity check on probes, VOI action and a detour task; transition/VOI/latent memory reported apart; no offline training or oracle in the resident. |
| 9 | Next smallest test: if component differences are inconclusive, run more worlds/seeds or a longer stage-5/6 budget before attaching any missing component; if a component hurts, ablate it and test an alternate existing memory (latent cause vs context) or consequence model on the same slices; SF requires an I1 known-feature adapter in a later task. |

## Registered criteria (fixed before running)

- Stage 5: unchanged-rule probe accuracy >= 0.8 and changed-rule probe accuracy >= 0.8 within the
  fixed budget of 8 changed-world tasks (at most `TASK_ACTIONS=8` experiences each = 64); recovery
  experiences is the first checkpoint where changed-rule accuracy reaches 0.8; context/latent/belief
  retention loss > 0.2 vs a control is a failure; ceiling/floor gaps < 0.2 are inconclusive.
- Stage 6: after-life solved rate >= fresh + 0.2 on the detour tasks after equal `NEW_LEARN=64`
  self-chosen new experiences, otherwise the result is a recorded negative; if fresh >= 0.9 the
  comparison is ceiling-inconclusive; recovery experiences is the first checkpoint (16/32/64 new
  experiences) where the frozen solved rate reaches 0.5.
- All differences < 0.2 are called inconclusive; no hypothesis, threshold or previous result is
  changed. Cost: CPU mean/p95/p99/max over timed resident operations during the whole life, state
  bytes and save/restore continuity (all probes, VOI action, one detour task identical after restore).

## Results on `val` (3 worlds x seeds 0,1,2; rendered from the run JSON by `lab.i1_life.render_report_i1c`)

Run command and settings are in [results/i1c-val-manifest.txt](../results/i1c-val-manifest.txt).
Tables below are copied from the JSON renderer in the same round (3 worlds x 3 seeds x 8 variants =
72 lives). `ch_rec_exp` / `det_*_rec` are `n/a` when the target was not reached within the fixed
budget; per-world ranges and the cumulative marginal table are in the rendered output.

| variant | seed | k_acc | k_own | k_del | A_solved | A_after | A_fresh | B_succ | B_after | B_fresh | s4_int_res | s4_int_both | s4_ceiling |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.438 | 32 | 0 | 0.250 | 0.500 | 0.000 | 0.700 | 0.700 | 0.700 | 0.250 | 0.125 | 1.000 |
| base | 1 | 0.750 | 32 | 0 | 0.750 | 0.500 | 0.000 | 0.700 | 0.700 | 0.700 | 0.250 | 0.125 | 1.000 |
| base | 2 | 0.688 | 32 | 0 | 0.500 | 0.500 | 0.000 | 0.700 | 0.700 | 0.700 | 0.375 | 0.250 | 1.000 |
| base_voi | 0 | 0.438 | 32 | 0 | 0.250 | 0.500 | 0.000 | 0.833 | 0.900 | 0.800 | 0.375 | 0.250 | 1.000 |
| base_voi | 1 | 0.750 | 32 | 0 | 0.750 | 0.500 | 0.000 | 0.867 | 0.900 | 0.900 | 0.250 | 0.125 | 1.000 |
| base_voi | 2 | 0.688 | 32 | 0 | 0.500 | 0.500 | 0.000 | 0.833 | 1.000 | 0.800 | 0.500 | 0.250 | 1.000 |
| base_voi_latent | 0 | 0.438 | 32 | 0 | 0.250 | 0.250 | 0.000 | 0.833 | 0.900 | 0.800 | 0.250 | 0.125 | 1.000 |
| base_voi_latent | 1 | 0.750 | 32 | 0 | 0.750 | 0.500 | 0.000 | 0.867 | 0.900 | 0.900 | 0.500 | 0.250 | 1.000 |
| base_voi_latent | 2 | 0.688 | 32 | 0 | 0.750 | 0.500 | 0.000 | 0.833 | 1.000 | 0.800 | 0.375 | 0.250 | 1.000 |
| base_voi_latent_consequence | 0 | 0.438 | 32 | 0 | 0.250 | 0.250 | 0.000 | 0.833 | 0.900 | 0.800 | 0.250 | 0.125 | 1.000 |
| base_voi_latent_consequence | 1 | 0.750 | 32 | 0 | 0.750 | 0.500 | 0.000 | 0.833 | 0.900 | 0.900 | 0.375 | 0.250 | 1.000 |
| base_voi_latent_consequence | 2 | 0.688 | 32 | 0 | 0.750 | 0.500 | 0.000 | 0.733 | 0.800 | 0.800 | 0.500 | 0.375 | 1.000 |
| belief | 0 | 0.438 | 32 | 0 | 0.250 | 0.500 | 0.000 | 0.833 | 0.900 | 0.800 | 0.375 | 0.250 | 1.000 |
| belief | 1 | 0.750 | 32 | 0 | 0.750 | 0.500 | 0.000 | 0.867 | 0.900 | 0.900 | 0.250 | 0.125 | 1.000 |
| belief | 2 | 0.688 | 32 | 0 | 0.500 | 0.500 | 0.000 | 0.833 | 1.000 | 0.800 | 0.500 | 0.250 | 1.000 |
| current | 0 | 0.438 | 32 | 0 | 0.250 | 0.500 | 0.000 | 0.833 | 0.900 | 0.800 | 0.375 | 0.250 | 1.000 |
| current | 1 | 0.750 | 32 | 0 | 0.750 | 0.500 | 0.000 | 0.867 | 0.900 | 0.900 | 0.250 | 0.125 | 1.000 |
| current | 2 | 0.688 | 32 | 0 | 0.500 | 0.500 | 0.000 | 0.833 | 1.000 | 0.800 | 0.500 | 0.250 | 1.000 |
| random | 0 | 0.000 | 32 | 0 | 0.000 | 0.000 | 0.000 | 0.467 | 0.300 | 0.600 | 0.000 | 0.000 | 1.000 |
| random | 1 | 0.000 | 32 | 0 | 0.000 | 0.000 | 0.000 | 0.600 | 0.600 | 0.400 | 0.000 | 0.000 | 1.000 |
| random | 2 | 0.000 | 32 | 0 | 0.000 | 0.000 | 0.000 | 0.600 | 0.500 | 0.500 | 0.000 | 0.000 | 1.000 |
| ceiling | 0 | 1.000 | 32 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 |
| ceiling | 1 | 1.000 | 32 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 |
| ceiling | 2 | 1.000 | 32 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 |

| variant | seed | ch_unchanged | ch_changed | ch_rec_exp | ch_exp | ch_fresh_unch | ch_fresh_chg | det_after | det_fresh | det_scratch | det_ceil | det_after_rec | det_fresh_rec | old_unch | old_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 1.000 | 0.400 | 22 | 47 | 0.837 | 1.000 | 0.250 | 1.000 | 0.000 | 1.000 | n/a | 32 | 0.860 | 0.400 |
| base | 1 | 0.953 | 0.600 | 33 | 37 | 0.698 | 0.800 | 0.250 | 1.000 | 0.000 | 1.000 | 32 | 32 | 0.744 | 0.600 |
| base | 2 | 0.911 | 0.200 | n/a | 43 | 0.744 | 0.600 | 0.250 | 1.000 | 0.000 | 1.000 | 24 | 32 | 0.767 | 0.200 |
| base_voi | 0 | 1.000 | 0.400 | 22 | 47 | 0.837 | 1.000 | 0.250 | 1.000 | 0.000 | 1.000 | n/a | 32 | 0.860 | 0.400 |
| base_voi | 1 | 0.953 | 0.600 | 33 | 37 | 0.698 | 0.800 | 0.250 | 1.000 | 0.000 | 1.000 | 32 | 32 | 0.744 | 0.600 |
| base_voi | 2 | 0.911 | 0.200 | n/a | 43 | 0.744 | 0.600 | 0.250 | 1.000 | 0.000 | 1.000 | 24 | 32 | 0.767 | 0.200 |
| base_voi_latent | 0 | 0.930 | 0.800 | 42 | 46 | 0.756 | 0.800 | 0.250 | 1.000 | 0.000 | 1.000 | 32 | 32 | 0.395 | 0.333 |
| base_voi_latent | 1 | 0.800 | 0.800 | 18 | 38 | 0.644 | 0.800 | 0.250 | 1.000 | 0.000 | 1.000 | n/a | 32 | 0.556 | 0.400 |
| base_voi_latent | 2 | 0.791 | 0.333 | n/a | 34 | 0.605 | 0.600 | 0.250 | 1.000 | 0.000 | 1.000 | 16 | 32 | 0.605 | 0.200 |
| base_voi_latent_consequence | 0 | 0.930 | 0.800 | 42 | 46 | 0.756 | 0.800 | 0.250 | 1.000 | 0.000 | 1.000 | 32 | 32 | 0.395 | 0.333 |
| base_voi_latent_consequence | 1 | 0.800 | 0.800 | 18 | 38 | 0.644 | 0.800 | 0.250 | 1.000 | 0.000 | 1.000 | n/a | 32 | 0.556 | 0.400 |
| base_voi_latent_consequence | 2 | 0.791 | 0.333 | n/a | 34 | 0.605 | 0.600 | 0.250 | 1.000 | 0.000 | 1.000 | 16 | 32 | 0.605 | 0.200 |
| belief | 0 | 1.000 | 0.400 | 22 | 47 | 0.822 | 1.000 | 0.250 | 1.000 | 0.000 | 1.000 | n/a | 32 | 0.860 | 0.400 |
| belief | 1 | 0.884 | 1.000 | 22 | 37 | 0.689 | 0.800 | 0.250 | 1.000 | 0.000 | 1.000 | 32 | 32 | 0.744 | 0.600 |
| belief | 2 | 0.911 | 0.200 | n/a | 43 | 0.744 | 0.600 | 0.250 | 1.000 | 0.000 | 1.000 | 24 | 32 | 0.837 | 0.200 |
| current | 0 | 0.953 | 0.400 | 22 | 48 | 0.837 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 32 | 32 | 0.400 | 0.200 |
| current | 1 | 0.860 | 0.800 | 32 | 37 | 0.721 | 0.800 | 0.250 | 1.000 | 0.000 | 1.000 | 64 | 32 | 0.744 | 0.600 |
| current | 2 | 0.911 | 0.200 | n/a | 43 | 0.744 | 0.600 | 0.250 | 1.000 | 0.000 | 1.000 | 32 | 32 | 0.465 | 0.200 |
| random | 0 | 0.000 | 0.000 | n/a | 64 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | n/a | n/a | 0.000 | 0.000 |
| random | 1 | 0.000 | 0.000 | n/a | 64 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | n/a | n/a | 0.000 | 0.000 |
| random | 2 | 0.000 | 0.000 | n/a | 64 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | n/a | n/a | 0.000 | 0.000 |
| ceiling | 0 | 1.000 | 1.000 | 0 | 32 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 16 | 16 | n/a | n/a |
| ceiling | 1 | 1.000 | 1.000 | 0 | 32 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 16 | 16 | n/a | n/a |
| ceiling | 2 | 1.000 | 1.000 | 0 | 32 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 16 | 16 | n/a | n/a |

| variant | seed | cpu_us_total | cpu_mean | cpu_p95 | cpu_p99 | cpu_max | cpu_n | state_bytes | save_us | restore_us | continuity | replays | contexts | obs | log | voi_counts | voi_mem | latent_causes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 224324.3 | 210.04 | 772.67 | 1404.86 | 3624.58 | 1068 | 24537 | 570.2 | 546.3 | yes | 0 | 1.0 | 151.0 | 0.0 | 0 | 0.0 | 0.0 |
| base | 1 | 186666.7 | 174.95 | 757.15 | 1361.62 | 2256.89 | 1027 | 24396 | 468.1 | 441.0 | yes | 0 | 1.0 | 130.0 | 0.0 | 0 | 0.0 | 0.0 |
| base | 2 | 176747.8 | 172.77 | 742.15 | 1356.02 | 2561.36 | 1023 | 24749 | 475.9 | 437.0 | yes | 0 | 1.0 | 141.0 | 0.0 | 0 | 0.0 | 0.0 |
| base_voi | 0 | 219671.6 | 186.80 | 768.19 | 1448.46 | 3113.45 | 1176 | 28516 | 519.3 | 499.6 | yes | 0 | 1.0 | 151.0 | 0.0 | 35 | 10.0 | 0.0 |
| base_voi | 1 | 192795.0 | 166.35 | 729.07 | 1158.41 | 2323.65 | 1146 | 28355 | 531.4 | 495.7 | yes | 0 | 1.0 | 130.0 | 0.0 | 32 | 10.0 | 0.0 |
| base_voi | 2 | 169100.0 | 153.73 | 736.32 | 1306.18 | 2652.03 | 1138 | 28709 | 535.7 | 644.2 | yes | 0 | 1.0 | 141.0 | 0.0 | 33 | 12.0 | 0.0 |
| base_voi_latent | 0 | 215173.2 | 184.07 | 753.52 | 1156.26 | 3261.61 | 1169 | 32929 | 574.4 | 555.3 | yes | 0 | 1.0 | 0.0 | 0.0 | 35 | 10.0 | 2.0 |
| base_voi_latent | 1 | 151627.8 | 130.60 | 736.86 | 1110.98 | 2656.89 | 1161 | 28728 | 540.2 | 508.5 | yes | 0 | 1.0 | 0.0 | 0.0 | 32 | 10.0 | 1.0 |
| base_voi_latent | 2 | 196216.7 | 168.14 | 751.86 | 1297.33 | 2611.61 | 1146 | 29117 | 544.2 | 554.5 | yes | 0 | 1.0 | 0.0 | 0.0 | 33 | 12.0 | 1.0 |
| base_voi_latent_consequence | 0 | 214104.6 | 183.00 | 752.78 | 1166.96 | 3242.30 | 1168 | 33008 | 558.1 | 562.1 | yes | 0 | 1.0 | 0.0 | 0.0 | 0 | 14.0 | 2.0 |
| base_voi_latent_consequence | 1 | 152224.5 | 133.41 | 735.95 | 1136.58 | 2450.66 | 1141 | 28818 | 566.1 | 532.9 | yes | 0 | 1.0 | 0.0 | 0.0 | 0 | 14.0 | 1.0 |
| base_voi_latent_consequence | 2 | 187100.9 | 163.98 | 749.55 | 1245.71 | 2415.47 | 1141 | 29205 | 659.0 | 580.9 | yes | 0 | 1.0 | 0.0 | 0.0 | 0 | 16.0 | 1.0 |
| belief | 0 | 210100.8 | 178.66 | 752.60 | 1355.62 | 3115.09 | 1176 | 31211 | 616.9 | 580.4 | yes | 0 | 1.0 | 150.0 | 0.0 | 35 | 10.0 | 150.0 |
| belief | 1 | 192870.4 | 168.30 | 760.52 | 1358.12 | 2698.82 | 1146 | 30656 | 579.1 | 545.9 | yes | 0 | 1.0 | 129.0 | 0.0 | 32 | 10.0 | 129.0 |
| belief | 2 | 164474.9 | 149.52 | 728.99 | 1301.42 | 2649.03 | 1138 | 31206 | 585.3 | 560.3 | yes | 0 | 1.0 | 141.0 | 0.0 | 33 | 12.0 | 141.0 |
| current | 0 | 208581.8 | 178.73 | 762.62 | 1213.49 | 2844.47 | 1176 | 40143 | 740.1 | 687.8 | yes | 0 | 2.0 | 156.0 | 165.0 | 35 | 10.0 | 0.0 |
| current | 1 | 186059.1 | 160.53 | 728.11 | 1265.04 | 2160.19 | 1146 | 39589 | 678.1 | 651.9 | yes | 0 | 2.0 | 140.0 | 152.0 | 32 | 10.0 | 0.0 |
| current | 2 | 160656.5 | 146.05 | 760.88 | 1415.58 | 2345.35 | 1138 | 39845 | 708.8 | 657.7 | yes | 0 | 2.0 | 143.0 | 153.0 | 33 | 12.0 | 0.0 |
| random | 0 | 3897.7 | 3.23 | 8.04 | 19.50 | 22.83 | 1205 | 12955 | 299.6 | 248.5 | yes | 0 | 0.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 |
| random | 1 | 3621.2 | 3.06 | 7.90 | 15.47 | 22.93 | 1184 | 12908 | 284.7 | 248.9 | yes | 0 | 0.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 |
| random | 2 | 3567.0 | 2.96 | 7.76 | 10.44 | 23.51 | 1206 | 12822 | 278.2 | 243.8 | yes | 0 | 0.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 |
| ceiling | 0 | 11999.7 | 14.53 | 93.39 | 194.33 | 233.62 | 823 | 9582 | 230.3 | 210.4 | yes | 0 | 0.0 | 0.0 | 0.0 | 0 | 1.0 | 0.0 |
| ceiling | 1 | 11107.4 | 13.50 | 94.11 | 192.14 | 206.51 | 823 | 9617 | 232.9 | 226.2 | yes | 0 | 0.0 | 0.0 | 0.0 | 0 | 1.0 | 0.0 |
| ceiling | 2 | 11156.6 | 13.56 | 92.20 | 192.55 | 215.66 | 823 | 9557 | 238.6 | 211.1 | yes | 0 | 0.0 | 0.0 | 0.0 | 0 | 1.0 | 0.0 |

Per-world ranges and cumulative marginal table (from the same JSON renderer): stage-5 changed
accuracy ranges are e.g. `base` seed 0 `0.333..0.400`, seed 1 `0.400..1.000`, seed 2 `0.000..0.333`;
`base_voi_latent` seed 0 `0.333..0.800`, seed 1 `0.600..1.000`, seed 2 `0.000..0.400`; stage-6
`det_after` ranges are `0.000..1.000` for `current` and `0.250..0.500` for `base`/`base_voi_latent`
(fresh median 1.000, ceiling 1.000, scratch 0.000). Marginal ladder deltas (same-seed medians):
`base_voi - base`: d_ch_rec_exp `0.000/0.000/n/a`, d_det_after_rec `n/a/0.000/0.000`,
d_det_gain `0.000` all seeds; `base_voi_latent - base_voi`: d_ch_rec_exp `+19.500/-15.000/n/a`,
d_det_after_rec `n/a/n/a/-8.000`, d_det_gain `0.000`; `consequence - latent`: all `0.000/n/a`.
The full rendered range and cumulative tables are reproducible from the manifest JSON with
`lab.i1_life.render_report_i1c`.

### What the run shows and does not show

- **Stages 1-4 reproduce the self-acquired pattern; stages 5-6 are mostly negative/inconclusive.**
  Every variant self-acquires 32 observations with delivered 0; stage-1 held-out accuracy is
  0.438/0.750/0.688, A held-out after-life 0.500 vs fresh 0.000, B success 0.700 (no VOI) to
  0.833-0.867 (with VOI), interaction resident 0.250-0.500 vs `both_independent` 0.125-0.250,
  `random` 0 and marked `ceiling` 1.000. Stage 4 is not repeated as a new claim.
- **Stage 5 partial rule change: unchanged knowledge is retained, changed rules are not recovered
  consistently within the fixed 64-experience budget.** Base unchanged accuracy is
  1.000/0.953/0.911 and changed accuracy 0.400/0.600/0.200; latent/base_voi_latent improves changed
  to 0.800/0.800/0.333 (seeds 0-1 meet both 0.8 criteria, seed 2 fails changed); consequence is
  identical to latent on stage 5 (VOI does not affect transition learning); belief gets
  0.400/1.000/0.200 and current 0.400/0.800/0.200. Recovery experiences are seed/noisy
  (22/33/n/a for base; 42/18/n/a for latent; 22/22/n/a for belief). Fresh controls given the exact
  same changed-world observations reach unchanged 0.605-0.837 and changed 0.600-1.000 (often better
  on changed), so old knowledge helps retention but does not give a consistent adaptation gain; any
  < 0.2 difference is inconclusive, and no component satisfies the registered target on all seeds.
- **Stage 6 new detour problem: no after-life advantage over a fresh individual with equal new
  experiences.** After-life medians are 0.250 on all seeds for base/base_voi/latent/consequence/
  belief (current seed 0 1.000, seeds 1-2 0.250), while fresh medians are 1.000 on all seeds
  after 64 new self-chosen observations (fresh reaches 0.5 at 16-32 experiences; det_after_rec is
  16-64 or n/a); scratch (planning from zero) is 0.000 and marked detour ceiling 1.000. Gains are
  -0.750..-0.500 for base/latent/consequence and -0.750..0 for current: a recorded negative, not
  a cumulative improvement. Old-world retention after detour learning drops (e.g. base old unchanged
  0.744-0.860 vs latent 0.395-0.605; latent is below base by >0.2 only on seed 0, -0.465, while
  seeds 1/2 are -0.188/-0.162, and latent is below belief by >0.2 on seed 0 (-0.465) and seed 2
  (-0.232)); context keeps 2 contexts but its active context is the detour, so this measures
  active-context accuracy and memory interference, not erased old contexts.
- **Component contributions are mostly inconclusive/zero on later stages.** VOI adds clear stage-3
  B success (0.700 -> 0.833-0.867) and slightly interaction success, but adds 0.000 to stage-5/6
  experiences. Latent-cause memory changes stage-5 recovery by +19.5/-15/n/a experiences and stage-6
  recovery by only -8 on seed 2 (other seeds n/a), with no gain in detour solved rate; consequence
  model adds 0.000 to stages 5-6 and is mixed on stage 3/4. SF known-feature component is absent
  (`lab/skill_sf_i0.py` missing), so it is not measured.
- **Cost, state and continuity.** Whole-life CPU totals are ~155-224 ms per resident life for the
  ladder (mean ~131-210 us per timed operation, p95 ~729-773 us, p99 ~1111-1448 us, max ~2.1-3.6
  ms), random ~3.6 ms and ceiling ~11 ms; timings are from a shared host and **not citable**.
  State bytes are ~24.4-24.7 KB base, ~28.4-28.7 KB +VOI, ~28.7-32.9 KB latent/consequence,
  ~30.7-31.2 KB belief, ~39.6-40.1 KB current, ~12.8-13.0 KB random, ~9.6 KB ceiling.
  Save/restore continuity is `yes` on all 72 lives (probe predictions, VOI action and a detour task
  identical after pickle round-trip); measured replays are 0 everywhere (no contradiction replay
  mechanism was triggered in these runs). Per-seed rows and all counters are in the rendered tables.

## Research validity (after)

| # | Check against the recorded runs |
|---|---|
| 0-1 | New knowledge: first stages-5/6 self-acquired I1 run and stepwise ablation. It shows partial rule change is retained on unchanged rules but changed rules are recovered consistently only by latent/context variants on 2/3 seeds (seed 2 below 0.8), and the new detour problem gives no after-life advantage over fresh (after 0.25 vs fresh 1.0 medians; negative result). Scope remains this controlled family on 3 worlds x 3 seeds; SF absent; `test` not used. |
| 2-3 | Leakage/controls: all resident observations are self-chosen or task-driven, delivered=0 in stages 2/5/6 (tested); fresh stage-5 control gets the same changed observations, stage-6 fresh gets the same 64 new observations; scratch 0, marked ceiling 1.0 on changed/detour, random floor ~0-0.6; only marked `ceiling` has TrueRules/PrivilegedVoiAgent and follows the current world; `test` refused by functions and CLI; no oracle in resident. |
| 4-5 | Difficulty/fairness: ceiling 1.0 and floor weak on decisive tasks; changed-rule target 0.8 not met on all seeds; stage-6 fresh reaches 1.0 (so comparison is ceiling-inconclusive under the fresh criterion, and no after-life > fresh + 0.2); gaps < 0.2 called inconclusive; same worlds/seeds/task slices/budgets; experiences/updates/predictions/replays/own/delivered/CPU/state/memory reported apart; shared-host CPU not citable. |
| 6-8 | Generalization/uncertainty/lifelong: disjoint held-out probes, changed-world target tasks, new detour tasks outside practice, per-world-seed JSON rows, per-seed medians + world ranges, curves and `n/a` recovery when target not reached; 3 worlds x 3 seeds x 8 variants small and flagged; one `Resident` object through stages 1-6 no reset; state bytes and pickle save/restore continuity; VOI/latent/transition memory apart; measured replays 0. |
| 9 | Unresolved: no consistent component gain on stages 5-6; latent helps stage-5 changed accuracy on seeds 0-1, but latent old-world unchanged retention is below base by >0.2 on seed 0 only (-0.465; seeds 1/2 -0.188/-0.162) and below belief by >0.2 on seeds 0 and 2 (-0.465/-0.232; seed 1 -0.188); consequence model only changes VOI; after-life detour is worse than fresh; old-world active-context retention drops. Next smallest tests: multiple self-acquisition policies and more worlds/seeds with a larger stage-2/5 self-acquisition budget; an active-context/old-context retention probe; known-feature SF adapter in a later task. Do not attach more mechanisms until these failure causes are separated. |

## R2 (2026-12-16): self-discovered composition, fresh-learning control, gap-directed VOI acquisition, shared transition memory, stages 5-6

Owner feedback r2 asks for minimal, non-duplicating follow-ups: (1) the existing stage-4 interaction
uses a **delivered composition rule** `mapped = inferred ^ int(item != goal)`; that result is kept
only as an integration demonstration, **not** as evidence of self-discovered composition, and a
self-discovery run without the rule is required; (2) a strong control: a fresh resident that can
learn during C tasks (not only a frozen fresh one); (3) knowledge-gap-directed acquisition using
VOI (`lab/e5a_voi.py`) compared with the current `SelfAcquirer` and simple exploration; (4) no
duplicated transition memory between `SelfAcquirer` and the world model; (5) continue stages 5-6.

### Selected minimal mechanism (before run)

- **Self-discovery of the A-B dependency.** New interaction policy `resident_discover` uses no
  delivered mapping rule: it keeps a small transparent `MappingLearner` over four candidate public
  mappings `(inferred, flip) -> object`: `inferred`, `xor_flip`, `const0`, `const1`. After each
  reached C task it sees only the public reward (and its own chosen object) and updates every
  candidate's score against the implied required object (`chosen` if reward=1 else `1-chosen`);
  it chooses with the currently best-scoring candidate (ties prefer `inferred`). No hidden object,
  flip flag or composition rule is given to the resident; `flip` is the observed post-op outcome
  `item != goal`. The delivered-rule policies remain marked as integration controls only.
- **Strong fresh-learning control.** `fresh_learning_delivered` and `fresh_learning_discover` start
  from a fresh individual with the same components (no stage-1/2/3 life knowledge), but can learn
  during the C tasks (`learn=True` for transition observations and the same mapping learner where
  applicable); their VOI is fresh. `both_independent` and marked `ceiling` remain controls.
- **Gap-directed acquisition with VOI.** Three stage-1/stage-6 self-acquisition policies on the same
  default `current` components: `self` (existing observed-frontier `SelfAcquirer`), `explore`
  (uniform random operation = simple exploration), and `gap_voi` (gap-directed). `gap_voi` uses the
  shared transition model to find operations with missing exact observations and scores untried
  pairs with the existing `e5a_voi._voi_gain(b=0.5, q, cost=1)` (q=1.0 when the operation has no
  model observations at all, q=0.75 when the operation already has some observations but this pair
  is missing; when all current-state pairs are known it follows the known operation whose result
  state has the highest summed VOI gap score). It chooses the highest-gain action.
- **Shared transition memory.** `SelfAcquirer`, `RandomExplorer` and `GapVoiAcquirer` hold no copied
  transition dictionary: they reference the resident's existing transition agent/model and read its
  exact observations (active context/cause via `_model_exact`); `observe` is a no-op because the
  world model already stored the observation. This removes duplicated transition memory.
- **Stages 5-6 continued** for all three acquisition variants inside one `Resident` object through
  stages 1-6 (`evaluate_i1r`), reusing the registered stage-5/6 code and metrics.

### Research validity (before) - R2

| # | Answer |
|---|---|
| 0 | Value: whether the resident can discover the A-B condition from public reward (not a delivered rule), whether prior life beats a fresh resident that learns during C, and whether VOI-directed gap acquisition beats current self-acquisition/random exploration on planning; small `val` pilot 3 worlds x 3 seeds x 3 acquisition variants (27 lives, each with 8 C-interaction tasks per policy and stages 5-6). |
| 1 | Claim: only this controlled I1 family on `val`; mapping learner is one transparent 4-hypothesis public-reward learner, not a general composition claim; delivered-rule results are integration demonstrations only; no `test`. |
| 2 | Shortcuts/leakage: the discover learner sees only `inferred` from its own VOI choice, observed `item != goal` after public `post_op`, its own chosen object and task reward; no hidden object, flip flag or `mapped` formula. Fresh-learning controls see the same public C observations and are tested on the same disjoint tasks. Acquirers read only the resident's own model observations; no oracle. `test` refused. |
| 3 | Controls: delivered-rule resident (marked integration demo), `resident_discover`, `both_independent` (natural independent A+B), `fresh_learning_delivered`, `fresh_learning_discover`, marked `ceiling`; acquisition controls `self`, `explore`, `gap_voi`, marked ceiling; stages 5/6 fresh/scratch/ceiling controls unchanged from i1c. |
| 4 | Discriminating difficulty: C-interaction has balanced hidden and flip (flip1 cannot be solved by independent A+B); mapping learner must discover `xor_flip` from reached rewards; C tasks are disjoint from stage-2 and conjunction slices; stage 5/6 use the same registered thresholds (changed/unchanged 0.8; detour fresh>=0.9 ceiling-inconclusive); differences < 0.2 inconclusive. |
| 5 | Fair comparison: same worlds/seeds/task slices/action budgets; all three acquisition variants use the same components and run all stages 1-6; delivered vs discover and fresh vs resident controls evaluated on the same interaction tasks and hidden/flip groups; experiences/updates/predictions/own/delivered/replays/CPU/memory reported apart; shared-host CPU not citable. |
| 6 | Generalization: held-out pairs/tasks/episodes, disjoint C slices, changed-world target tasks/probes and detour tasks; only `val`, never `test`. |
| 7 | Outcomes/uncertainty: per-world-seed JSON rows and per-seed medians; 8 C tasks per family per world are small; mapping hypothesis scores, finished/abandoned/timeouts, per-flip success, recovery `n/a` if not reached; differences < 0.2 inconclusive. |
| 8 | Lifelong/cost: one `Resident` object through stages 1-6 per run; shared transition memory means no duplicate acquirer transition dictionary; stages 5/6 run in the same life; state bytes/continuity and CPU samples retained; CPU timings not citable. |
| 9 | Next smallest test: if `resident_discover` fails, increase C task count or expose the mapping learner's candidate evidence; if fresh learning ties or beats resident, prior-life benefit is not established; if `gap_voi` does not beat `self`/`explore`, try a larger stage-1 budget or a task-goal-directed gap score before adding any mechanism. |

### Registered R2 criteria (fixed before run)

- Self-discovery is supported only if `resident_discover` overall interaction success exceeds
  `both_independent` by >= 0.2 and its `flip1_success` exceeds `both_independent` by >= 0.2; a prior
  life benefit over fresh learning is claimed only if resident >= fresh-learning control + 0.2.
- Strong fresh-learning control: fresh individual with same components, `learn=True` during C and
  (for discover) the same mapping learner; resident must beat it by >= 0.2 for a prior-life claim.
- Acquisition: `gap_voi` is supported only if it beats both `self` and `explore` by >= 0.2 on at
  least one primary planning measure (stage-2 held-out A-after or stage-6 after-life detour rate)
  without losing > 0.2 on stage-5 unchanged retention; otherwise the result is inconclusive or
  negative. Stage-5/6 thresholds remain exactly as registered in i1c.

### Results R2 on `val` (3 worlds x seeds 0,1,2; rendered from the JSON by `lab.i1_life.render_report_i1r`)

Run 2026-12-16 in the gate container via `python -m lab.i1_life --suite i1r --split val --worlds 3
--seeds 0,1,2 --variants self,explore,gap_voi --commit unknown --dirty yes --image
python:3.13.18-slim`; manifest section appended to
[results/i1c-val-manifest.txt](../results/i1c-val-manifest.txt). `self` = observed-frontier
`SelfAcquirer`, `explore` = uniform random exploration, `gap_voi` = VOI gap-directed acquirer;
all use the same `current` components (`TrackedContext` + `LearnedVoiAgent`) and one resident
through stages 1-6. The delivered-rule stage-4 result in the i1c section above is **integration
demonstration only**, not self-discovery evidence.

| variant | seed | k_acc | A_sol | A_after | B_succ | ch_unch | ch_chg | ch_rec | det_after | det_fresh | det_after_rec | cpu_us | state_bytes | cont |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| self | 0 | 0.438 | 0.250 | 0.500 | 0.833 | 0.907 | 0.800 | 14 | 1.000 | 1.000 | 64 | 142657.8 | 40204 | yes |
| self | 1 | 0.750 | 0.750 | 0.500 | 0.867 | 0.860 | 0.800 | 33 | 0.250 | 1.000 | 64 | 132737.4 | 39257 | yes |
| self | 2 | 0.688 | 0.500 | 0.500 | 0.833 | 0.884 | 0.000 | n/a | 0.250 | 1.000 | 24 | 119371.3 | 34223 | yes |
| explore | 0 | 0.625 | 0.250 | 0.375 | 0.833 | 0.953 | 0.400 | 37 | 0.000 | 1.000 | 64 | 124624.7 | 38169 | yes |
| explore | 1 | 0.688 | 0.500 | 0.375 | 0.867 | 0.907 | 0.400 | n/a | 0.000 | 0.000 | n/a | 113944.1 | 37605 | yes |
| explore | 2 | 0.562 | 0.500 | 0.625 | 0.833 | 0.930 | 0.667 | 39 | 0.000 | 0.000 | n/a | 123952.1 | 32756 | yes |
| gap_voi | 0 | 0.812 | 0.500 | 0.500 | 0.833 | 0.977 | 0.600 | n/a | 0.250 | 1.000 | 64 | 122137.2 | 35378 | yes |
| gap_voi | 1 | 0.750 | 0.750 | 0.625 | 0.867 | 0.956 | 0.400 | 40 | 0.250 | 1.000 | 64 | 124852.9 | 35115 | yes |
| gap_voi | 2 | 0.688 | 0.000 | 0.375 | 0.833 | 0.884 | 1.000 | 30 | 0.250 | 1.000 | 64 | 136904.8 | 40453 | yes |

| variant | seed | policy | succ | h0 | h1 | f0 | f1 | upd | own | best_mapping |
|---|---|---|---|---|---|---|---|---|---|---|
| self | 0 | resident_delivered | 0.375 | 0.500 | 0.250 | 0.500 | 0.250 | 0 | 39 | - |
| self | 0 | resident_discover | 0.250 | 0.500 | 0.000 | 0.500 | 0.000 | 0 | 39 | xor_flip |
| self | 0 | both_independent | 0.250 | 0.250 | 0.000 | 0.500 | 0.000 | 0 | 36 | - |
| self | 0 | fresh_learning_delivered | 0.125 | 0.000 | 0.000 | 0.000 | 0.250 | 54 | 57 | - |
| self | 0 | fresh_learning_discover | 0.125 | 0.000 | 0.000 | 0.000 | 0.250 | 54 | 57 | xor_flip |
| self | 0 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 40 | - |
| self | 1 | resident_delivered | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 | 0 | 43 | - |
| self | 1 | resident_discover | 0.125 | 0.250 | 0.000 | 0.250 | 0.000 | 0 | 43 | xor_flip |
| self | 1 | both_independent | 0.125 | 0.250 | 0.250 | 0.250 | 0.000 | 0 | 36 | - |
| self | 1 | fresh_learning_delivered | 0.250 | 0.250 | 0.250 | 0.000 | 0.500 | 54 | 55 | - |
| self | 1 | fresh_learning_discover | 0.125 | 0.000 | 0.250 | 0.000 | 0.250 | 54 | 55 | inferred |
| self | 1 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 40 | - |
| self | 2 | resident_delivered | 0.500 | 0.750 | 0.250 | 0.500 | 0.500 | 0 | 42 | - |
| self | 2 | resident_discover | 0.375 | 0.500 | 0.250 | 0.250 | 0.250 | 0 | 42 | xor_flip |
| self | 2 | both_independent | 0.250 | 0.250 | 0.250 | 0.500 | 0.000 | 0 | 38 | - |
| self | 2 | fresh_learning_delivered | 0.125 | 0.250 | 0.000 | 0.250 | 0.250 | 49 | 49 | - |
| self | 2 | fresh_learning_discover | 0.125 | 0.250 | 0.000 | 0.250 | 0.250 | 49 | 49 | xor_flip |
| self | 2 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 40 | - |
| explore | 0 | resident_delivered | 0.375 | 0.500 | 0.250 | 0.500 | 0.250 | 0 | 45 | - |
| explore | 0 | resident_discover | 0.250 | 0.500 | 0.000 | 0.500 | 0.000 | 0 | 45 | xor_flip |
| explore | 0 | both_independent | 0.250 | 0.250 | 0.000 | 0.500 | 0.000 | 0 | 41 | - |
| explore | 0 | fresh_learning_delivered | 0.125 | 0.000 | 0.000 | 0.000 | 0.250 | 54 | 57 | - |
| explore | 0 | fresh_learning_discover | 0.125 | 0.000 | 0.000 | 0.000 | 0.250 | 54 | 57 | xor_flip |
| explore | 0 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 40 | - |
| explore | 1 | resident_delivered | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 | 0 | 46 | - |
| explore | 1 | resident_discover | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 | 0 | 46 | inferred |
| explore | 1 | both_independent | 0.125 | 0.250 | 0.000 | 0.250 | 0.000 | 0 | 43 | - |
| explore | 1 | fresh_learning_delivered | 0.250 | 0.250 | 0.250 | 0.000 | 0.500 | 54 | 55 | - |
| explore | 1 | fresh_learning_discover | 0.125 | 0.000 | 0.250 | 0.000 | 0.250 | 54 | 55 | inferred |
| explore | 1 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 40 | - |
| explore | 2 | resident_delivered | 0.500 | 0.500 | 0.250 | 0.250 | 0.750 | 0 | 44 | - |
| explore | 2 | resident_discover | 0.375 | 0.500 | 0.250 | 0.250 | 0.250 | 0 | 44 | xor_flip |
| explore | 2 | both_independent | 0.125 | 0.250 | 0.000 | 0.250 | 0.000 | 0 | 35 | - |
| explore | 2 | fresh_learning_delivered | 0.125 | 0.250 | 0.000 | 0.250 | 0.250 | 49 | 49 | - |
| explore | 2 | fresh_learning_discover | 0.125 | 0.250 | 0.000 | 0.250 | 0.250 | 49 | 49 | xor_flip |
| explore | 2 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 40 | - |
| gap_voi | 0 | resident_delivered | 0.375 | 0.500 | 0.250 | 0.500 | 0.250 | 0 | 46 | - |
| gap_voi | 0 | resident_discover | 0.250 | 0.500 | 0.000 | 0.500 | 0.000 | 0 | 46 | xor_flip |
| gap_voi | 0 | both_independent | 0.250 | 0.250 | 0.250 | 0.500 | 0.000 | 0 | 41 | - |
| gap_voi | 0 | fresh_learning_delivered | 0.125 | 0.000 | 0.000 | 0.000 | 0.250 | 54 | 57 | - |
| gap_voi | 0 | fresh_learning_discover | 0.125 | 0.000 | 0.000 | 0.000 | 0.250 | 54 | 57 | xor_flip |
| gap_voi | 0 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 40 | - |
| gap_voi | 1 | resident_delivered | 0.250 | 0.250 | 0.500 | 0.250 | 0.500 | 0 | 47 | - |
| gap_voi | 1 | resident_discover | 0.250 | 0.250 | 0.250 | 0.250 | 0.000 | 0 | 47 | const0 |
| gap_voi | 1 | both_independent | 0.250 | 0.250 | 0.250 | 0.250 | 0.000 | 0 | 41 | - |
| gap_voi | 1 | fresh_learning_delivered | 0.250 | 0.250 | 0.250 | 0.000 | 0.500 | 54 | 55 | - |
| gap_voi | 1 | fresh_learning_discover | 0.125 | 0.000 | 0.250 | 0.000 | 0.250 | 54 | 55 | inferred |
| gap_voi | 1 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 40 | - |
| gap_voi | 2 | resident_delivered | 0.375 | 0.250 | 0.500 | 0.250 | 0.250 | 0 | 45 | - |
| gap_voi | 2 | resident_discover | 0.125 | 0.250 | 0.000 | 0.250 | 0.000 | 0 | 45 | xor_flip |
| gap_voi | 2 | both_independent | 0.250 | 0.250 | 0.250 | 0.250 | 0.000 | 0 | 40 | - |
| gap_voi | 2 | fresh_learning_delivered | 0.125 | 0.250 | 0.000 | 0.250 | 0.250 | 49 | 49 | - |
| gap_voi | 2 | fresh_learning_discover | 0.125 | 0.250 | 0.000 | 0.250 | 0.250 | 49 | 49 | xor_flip |
| gap_voi | 2 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 40 | - |

### What R2 shows and does not show

- **Delivered-rule integration remains a demonstration, not self-discovery.** `resident_delivered`
  solves 0.250-0.500 of 8 interaction tasks (ceiling 1.000), but it uses the supplied
  `mapped = inferred ^ int(item != goal)` rule and is marked as an integration control only.
- **Self-discovered composition is not supported by this pilot.** `resident_discover` (public
  reward, no delivered mapping rule) reaches 0.125-0.375 overall, with flip1 success 0.000-0.250;
  `both_independent` is 0.125-0.250 (flip1 0.000 always). The required >= 0.2 gain over
  `both_independent` on both overall and flip1 is not met on any seed (self seed 2 +0.125; gap_voi
  seed 2 lower); the final best hypothesis is `xor_flip` on 7/9 variant-seeds, but task planning
  failures prevent turning it into success. Strong fresh-learning controls are 0.125-0.250
  (`fresh_learning_delivered`) and 0.125 (`fresh_learning_discover`), so no prior-life advantage
  over a fresh learner reaches 0.2 consistently either; this is a recorded negative/inconclusive
  result for self-discovered composition on 8 tasks.
- **Gap-directed VOI acquisition is not a consistent improvement over `self` or `explore`.**
  `gap_voi` improves stage-1 held-out accuracy on seed 0 (0.812 vs self 0.438, explore 0.625) and
  has higher stage-5 unchanged retention (0.977/0.956/0.884), but A-after is 0.500/0.625/0.375 vs
  self 0.500/0.500/0.500 and explore 0.375/0.375/0.625; stage-6 after-life is 0.250 on all seeds
  vs self 1.000/0.250/0.250 and explore 0.000/0.000/0.000. No primary measure has a >= 0.2 gain
  over both controls on all seeds/medians; the pre-registered support criterion is not met, a
  recorded negative/inconclusive result. `explore` has weak stage-5 changed accuracy
  (0.400/0.400/0.667).
- **Stages 5-6 continue on the same self-directed life and remain mostly negative.** Stage 5
  changed accuracy is 0.800/0.800/0.000 (self), 0.400/0.400/0.667 (explore), 0.600/0.400/1.000
  (gap_voi) against target 0.8 (unchanged retention 0.884-0.977 on all but explore seed1 0.907;
  gap_voi seed1 0.956); fresh stage-6 is 1.000 on all seeds except where fresh also 0.000 on
  explore seeds 1-2, while after-life is 0.250 except self seed 0 (1.000), so no after-life +
  0.2 gain is established and the fresh >= 0.9 ceiling-inconclusive condition applies where fresh
  solves 1.000. All `val`; no `test`.
- **Shared memory and cost.** `SelfAcquirer`/`Explore`/`GapVoiAcquirer` have no copied transition
  dictionary (`acquirer.transition` is the resident transition; `known()` reads the active model's
  exact observations, `observe()` is a no-op); next-action decisions use shared data (mechanism
  tests). All 27 lives are continuous (`yes`), state bytes ~34-40 KB (current components), CPU
  totals ~114-143 ms (shared host, not citable), replays 0.

### Research validity (after) - R2

| # | Check against the recorded runs |
|---|---|
| 0-1 | New knowledge: delivered-rule integration results are separated from self-discovery; the transparent public-reward mapping learner often selects `xor_flip` (7/9 variant-seeds), yet `resident_discover` does not beat `both_independent` by >= 0.2 on overall/flip1; gap_voi does not beat both self and explore by >= 0.2 on primary planning measures; stages 5-6 remain negative/inconclusive. Limited to 3 worlds x 3 seeds x 8 C tasks on this family; no `test`. |
| 2-3 | Leakage/controls: discover learner sees only inferred object, observed `item != goal` after public `post_op`, own chosen object and task reward; no hidden object, flip flag or mapping formula. Strong controls include fresh-learning delivered/discover (learn=True during C, same tasks), both_independent, ceiling 1.000; acquisition controls self/explore/gap_voi; no oracle in resident. |
| 4-5 | Difficulty/fairness: ceiling 1.000, both_independent low, resident discover low; fresh-learning controls tested; same worlds/seeds/tasks/budgets; shared transition memory removes duplicate acquirer dictionary; experiences/updates/own/delivered/replays/CPU/state reported; shared-host CPU not citable; differences < 0.2 inconclusive. |
| 6-8 | Generalization/uncertainty/lifelong: disjoint interaction tasks and held-out/detached probes, 3x3 pilot flagged small, per-world-seed JSON rows; one resident through stages 1-6; state bytes and continuity; 8 C tasks small and negative/inconclusive noted. |
| 9 | Next smallest test: separate planning failure from mapping failure (e.g. evaluate mapping learner with a strong/frozen transition planner or more C tasks/larger reward feedback), and test a goal-directed gap score with more stage-1 budget; do not attach more mechanisms before this separation. |

