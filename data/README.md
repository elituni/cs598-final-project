# Task 10 replay data

Each analysis uses the saved first-stage expert decision on a title and abstract as its reference. An expert Advance means the report moves to full-text review. The public export was filtered for usable titles and abstracts and screened for overlapping entries before sampling.

| Folder | Review | Eligible Advances | Eligible Drops | Scored Advances | Scored Drops |
| --- | --- | ---: | ---: | ---: | ---: |
| `lpvr` | Lopinavir–ritonavir for hospitalized patients with COVID-19 | 78 | 1,152 | 78 | 36 |
| `ivm` | Ivermectin for COVID-19 | 30 | 183 | 30 | 36 |
| `raynauds` | Acupuncture for Raynaud syndrome | 4 | 784 | 4 | 36 |
| `ssri` | SSRIs for COVID-19 | 25 | 3,129 | 25 | 36 |

The study scored every eligible Advance and a uniform sample of 36 Drops per review. The four main samples contain 281 reports. [protocol.json](protocol.json) fixes the review roles, model order, tolerance, error benchmarks, and audit seed. [inventory.json](inventory.json) records the counts before and after filtering.

## Files in each review

- `votes.jsonl` has one row per report. Each contains the opaque ID, expert label (`Keep` or `Drop`), Qwen and Luna votes (`K` or `D`), Qwen’s Drop score, Luna’s reported confidence, and two derived quote-check flags. `verbatim_quote` records a literal match to the abstract plus a stated eligibility criterion. `explicit_study_type` also requires a matching study-type cue in the title and quote.
- `design.json` records the sampling rule, seed, full class sizes, and locked IDs.
- `scope.json` records the review title, reference label provenance, and the original criteria hash.
- `recorded-effort.json` records historical counters, including model tokens and decisions. Staff time is unmeasured.

[example.json](example.json) connects the demo to one source report. Its Luna explanation is paraphrased. The two Wilson JSON files carry the separate historical calculation check and calibration summaries. The source and held-out analyses use the four review folders above.

This compact bundle retains the fields used in the statistical replay, with the source publication title for one demo example. To retrieve the archive text and original review criteria, use the [public archive supplement](https://zenodo.org/records/13998429) and the [screening study’s criteria appendix](https://www.jmir.org/2024/1/e48996#app1).

## Original model setup

Both models received the same screening instruction, review criteria, title, and abstract. The screening inputs excluded expert labels and the other model’s votes. Qwen3.5-4B ran locally through llama.cpp in non-thinking mode with 4-bit weights and an Advance/Drop token decision. GPT-6 Luna ran in Codex with low reasoning in a fresh context per packet of up to eight reports. The full configuration strings are in [protocol.json](protocol.json).

The replay preserves all analysis values from the original Task 10 output. Its file hashes describe this compact bundle. The [export script](../tools/export_saved_votes.py) shows how the source records and model votes were aligned and how quote checks were derived.

The [archive preparation code](../tools/prepare_reviews.py) shows how the four public exports were filtered and the blind inputs created. The [Qwen driver](../tools/qwen_cpu.py) and [Luna driver](../tools/luna_blind.py) retain the Task 10 generation logic with explicit files for the review instructions. These drivers document the original model run. The self-contained replay begins from the bundled votes and works with Python alone.
