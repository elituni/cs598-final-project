# CS598 Task 11 · Certifying paired AI screeners

The confirmatory audit tested one fixed ordered pair at equal workload on 30 randomly drawn families from a 44-family eligible bank. A separate frozen transfer study issued certificates before scoring nine ordered pairs on 36 new review families, with exact limits from the random draw of 30. The later comparability and prediction-interval analyses reuse that bank as exploratory backtests.

- [Eight-page ACL paper](certifier-confirmatory-study-t11.pdf)
- [Course deck, beginning of Task 11](https://docs.google.com/presentation/d/1HHBfrN_nqNtPsjy0aWV2tS9XD-7T379LLyIlaMEj_0E/edit#slide=id.cs598_t11_title)
- [Expanded iteration slides, source text](report/task11-iteration-slides.tsv)

## Offline replay

From the repository root with Python 3.11 or newer:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r t11/requirements-replay.txt
python -B t11/replay_release.py
python -B -m unittest discover -s t11/expansion
```

The replay runs in a temporary copy and makes no API calls. It reproduces source certificate issuance and the exact family-level matched audit test, the nine-pair transfer and source-audit analyses, the transfer spending and token totals, and all three comparability and prediction results. It checks the issued source vote hashes and the transfer reservation order. The archived result files remain unchanged during replay.

For the synthetic controls, run `python -B t11/controlled.py /tmp/task11-controlled-replay.json` and compare it to [controlled-results.json](controlled-results.json). The earlier hosted pilot is replayed from frozen votes. Historical dry-run outputs are included as frozen results. The full-text inputs required by the original request-hash verifiers are available from their original archives. The CLEF development replay uses the [pinned original vote ZIP](https://doi.org/10.5281/zenodo.24543734):

```sh
python -B t11/clef_replay.py /path/to/ensemble_screening_llm_data_v1.zip /tmp/task11-clef-replay
python -B t11/expansion/pilot_allocation.py /path/to/ensemble_screening_llm_data_v1.zip /tmp/task11-allocation.json
```

Compare to [CLEF results](clef-replay/results.json) and [allocation development results](expansion/allocation-development.json).

## Study record

| Artifact | Contents |
|---|---|
| [Confirmatory plan](expansion/confirmatory-run/plan-original.json) and [draw](expansion/confirmatory-run/selection.json) | Routes, prompts, operating policies, seed and selected families |
| [Sources and targets](transfer/fresh-run/protocol-original.json) and [transfer runner lock](transfer/fresh-run/run-lock.json) | Models and ordered roles, matched designs, gates, prompts and routes |
| [Primary result](expansion/confirmatory-run/results.json) and [transfer result](transfer/fresh-run/results.json) | Exact audit expectations and family test, prospective gate and dependence comparisons |
| [Transfer verification](transfer/fresh-run/verified.json), [provider meter](transfer/fresh-run/meter-verification.json) and [staff-time estimate](expansion/human-effort.json) | Calls, token sums, costs, accounting precision and benchmark |
| [Exploratory outputs](../output) | Full review-level risk–coverage and prediction results, split sensitivity and target-audit replay |
| [Archive input locks](expansion/archive-inputs.json) and [archive restoration](expansion/restore_archives.py) | Original inputs and pinned retrievable source archives |

Released frame rows retain record IDs, expert labels and the exact review criteria used for comparability. They omit individual report titles and abstracts. Compressed receipts retain votes, costs, usage counts and request hashes, and omit raw provider messages and generation identifiers. The original plan and issuance files retain the full-frame digest; the offline plan and primary issuance carry the digest of the reduced frame. Reproducing provider requests or re-running title-overlap checks requires restoring the original archive texts. The raw verifiers and inference code are included for that purpose. The distinction matters because a saved, verifiable calculation from frozen votes does not establish that a fresh model call returns the same vote.

To rebuild the manuscript, generate its inputs with `python -B t11/report/make_confirmatory.py /tmp/task11-paper`. Copy `t11/report/{confirmatory-paper.tex,references.tex,acl.sty}` to that output folder and compile `confirmatory-paper.tex` with a current LaTeX installation, such as Tectonic or latexmk. The Task 10 reproduction continues to live at the repository root.
