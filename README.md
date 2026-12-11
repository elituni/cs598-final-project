The [Task 11 paper, study code, and offline replay](t11/README.md) are included on this branch.

# Task 10 reviewer certifier

When two AI reviewers screen the same reports, do they tend to miss the same ones? The certifier uses archived expert screening decisions and paired model votes to report each model’s errors, shared misses, and evidence about practical independence. The replay then checks the source findings on separate review archives.

## Run it

Use Python 3.11 or later. The project uses the standard library. From this repository:

```sh
python3 -m certifier.replay
python3 -m unittest discover -s tests -v
```

The replay uses bundled votes from Qwen3.5-4B and GPT-6 Luna. It prints the source, held-out, and audit results and writes the full JSON reports to a fresh temporary directory. To keep the results together in the repository, use `python3 -m certifier.replay --output results` with a fresh directory.

| Review | Role | Dependence finding |
| --- | --- | --- |
| Lopinavir–ritonavir for COVID-19 | Source | Meaningful positive dependence (+54.1 percentage points) |
| Ivermectin for COVID-19 | Held-out target | Confirmed source finding (+78.6 percentage points) |
| Acupuncture for Raynaud syndrome | Held-out target | Inconclusive |
| SSRIs for COVID-19 | Reserved audit review | Inconclusive |

On the source archive, both models missed 4 of 78 expert Advances. Among sampled expert Drops, the agreement rule’s estimated false-advance rate was 80.6%, with a 95% finite-archive interval of 59.8% to 93.6%. The archive intervals describe sampling uncertainty for saved model outputs. Held-out reviews provide separate evidence about transfer.

## Where to look

| If you want to see… | Open… |
| --- | --- |
| Slides, speaking cues, and the three-command live demo | [Presentation guide](PRESENTATION.md) |
| Error rates, paired counts, and the ±3-point rule | [certifier/core.py](certifier/core.py), especially `certify` and `dependence` |
| How the finite-archive count bounds are calculated | [certifier/bounds.py](certifier/bounds.py) |
| How the source is issued, checked on targets, and replayed in an audit | [certifier/replay.py](certifier/replay.py), especially `compare` and `iteration` |
| Confidence and quote ablations, workload comparisons, and review-majority baseline | [certifier/comparisons.py](certifier/comparisons.py) |
| The review split, vote schema, and data provenance | [data/README.md](data/README.md) |
| Archive preparation and model inference | [tools/prepare_reviews.py](tools/prepare_reviews.py), [tools/qwen_cpu.py](tools/qwen_cpu.py), and [tools/luna_blind.py](tools/luna_blind.py) |
| How the saved raw run was turned into the portable bundle | [tools/export_saved_votes.py](tools/export_saved_votes.py) |
| Tests of the core, comparisons, and replay | [tests](tests) |

## Use your own paired votes

```sh
python3 -m certifier.core --help
```

The core CLI accepts an expert label file, two vote files, a sampling design, and a configuration. Expert rows use `{"id":"report-id","label":"Keep"}` for Advance and `"Drop"` for Drop. Each model uses `{"id":"report-id","verdict":"K"}` for Advance or `"D"` for Drop. The sampling design gives the full counts in each expert class and the locked sample IDs. Use [the source design](data/reviews/lpvr/design.json) as a shape example. The configuration supplies `scope`, `pair`, `alpha`, and any tolerance or benchmark. The [Task 10 protocol](data/protocol.json) contains the settings for this study. The certificate reports the evidence so the review team can decide how to use it.
