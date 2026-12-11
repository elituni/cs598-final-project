# Reproduce the Task 11 study

The primary validation compares balanced and uniform audits of an archived, expert-labeled screening frame. Both methods see the same first-reviewer census, run at the same second-reviewer call budget, and use the same interval construction. The separate transfer study tests whether decisions issued on old reviews carry to new ones.

## 1. Set up the published release

Clone the Task 11 branch with an account that can read the private GitHub repository. Run the remaining commands from the checkout root. The verified environment used Python 3.14.10 on Linux. The pinned NumPy and SciPy packages support Python 3.11 or newer. Use the verified Python version if exact JSON comparisons differ across environments.

```sh
git clone --single-branch --branch task11-final https://github.com/elituni/task10-certifier.git
cd task10-certifier
git rev-parse HEAD
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r t11/requirements-replay.txt
export OPENBLAS_NUM_THREADS=1
```

Keep the printed commit ID with any reproduction record. After installing dependencies, the analyses and unit tests run offline with no provider account or API credentials.

## 2. Verify the core results

```sh
python -B t11/replay_release.py
python -B -m unittest discover -s t11 -p test_t11.py
python -B -m unittest discover -s t11/expansion
git status --short
```

A successful replay ends with `Verified source decisions, frozen results, transfer accounting and report values.` The runner works in a temporary copy. It reconstructs the original hosted pilot analyses, matched audit, source issuance and prospective comparisons. It checks the saved transfer votes against the compact receipts, re-sums route-level tokens and charges, checks target reservation order against the saved issuance timestamp, and regenerates all three exploratory JSON outputs. Replay also invokes the manuscript generator. The checkout stays clean.

| Paper evidence | Expected check | Frozen input or result |
| --- | --- | --- |
| Pre-use audit, Table 1 and Figure 1 | 30 sampled of 44 eligible families. The mean probability of a correct decisive dependence finding is 47.4% for uniform auditing and 91.0% for balanced auditing. 24 families clear the five-point threshold, with an exact one-sided 95% lower bound of 32/44. | [Locked protocol and seeds](expansion/confirmatory_protocol.json), [draw](expansion/confirmatory-run/selection.json), [matched source samples](expansion/confirmatory-run/source-samples.json), [family results and exact test](expansion/confirmatory-run/results.json) |
| Prospective transfer, Table 2 | Nine ordered pairs on the 36-family bank. In the 30-family sample, BD reproduces the positive warning on 26 families and LH has 24 false admissions. | [Original transfer protocol](transfer/fresh-run/protocol-original.json), [family assignments and seed](transfer/fresh-run/frames.json), [issued decisions](transfer/fresh-run/issued.json), [comparisons and exact bounds](transfer/fresh-run/results.json), [audit-allocation sensitivity](transfer/fresh-run/stratified-results.json) |
| Comparability, prediction and target-audit backtests | The three JSON replays compare equal to the released outputs. These hold the seven-rule results, 95% interval summaries, split sensitivity and simulated target audits. | [Criteria comparability](../output/t11-comparability-analysis.json), [rule search and prediction](../output/t11-prediction-and-comparability.json), [interval narrowing and audit effort](../output/t11-narrower-intervals.json) |
| Calls, tokens, charges and human effort | The matched-audit study cost USD 0.525697485. The transfer panel used 68,103 scored requests, 40,592,631 prompt tokens and 603,440 completion tokens for USD 8.563665841. Combined recorded charges including pilots were USD 9.69535724464. | [Primary accounting under `usage`](expansion/confirmatory-run/results.json), [transfer verification](transfer/fresh-run/verified.json), [meter reconciliation](transfer/fresh-run/meter-verification.json), [staff estimate and timing runs](expansion/human-effort.json) |

### Models and prompts

The confirmatory pair is Gemma 3 27B followed by blinded Mistral Small 3.2 24B. The original confirmatory plan locks the exact prompt and API routes. The transfer protocol names the ordered model slots and thresholds, and its runner lock maps each slot to its exact prompt and provider route. For the hosted pilot, use the panel file and the source and target locks. Raw and reduced lock variants are included so their scopes can be distinguished. [Confirmatory plan](expansion/confirmatory-run/plan-original.json), [transfer runner lock](transfer/fresh-run/run-lock.json), [pilot panel](panel.json), [pilot source lock](source-lock-original.json), [pilot target lock](data/targets-lock-original.json)

### Independent check of the primary family bound

This uses the stored per-family effects and a separate rational-arithmetic implementation. Expect the exact finite-bank tail `0` and lower limit `8/11`, equivalent to 32/44.

```sh
python -B - <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, "t11/expansion")
from verify_confirmatory import verify_statistics

results = Path("t11/expansion/confirmatory-run/results.json")
verify_statistics(json.loads(results.read_text()))
PY
```

## 3. Rebuild the published paper

Use Tectonic 0.17.0 and its LaTeX bundle. The first compilation can download bundle files. A populated Tectonic cache also supports `--only-cached`. The manuscript input generator writes the numerical definitions, family-effect figure and a summary slide specification.

```sh
build_dir=$(mktemp -d)
python -B t11/report/make_confirmatory.py "$build_dir"
cp t11/report/confirmatory-paper.tex t11/report/references.tex t11/report/acl.sty "$build_dir/"
tectonic -X compile --outdir "$build_dir" "$build_dir/confirmatory-paper.tex"
pdfinfo "$build_dir/confirmatory-paper.pdf"
pdfinfo -url "$build_dir/confirmatory-paper.pdf"
```

The build should produce seven pages of main text and one references page. On systems with Poppler installed, `pdfinfo` checks the page count and link targets, and `pdftoppm` renders pages for a layout check. Document metadata and rendering can vary with the TeX bundle. The released PDF is the checked submission copy. [Paper](certifier-confirmatory-study-t11.pdf), [editable paper source](report/confirmatory-paper.tex), [iteration slide text](report/task11-iteration-slides.tsv)

## 4. Replay development, prediction and timing details

Use fresh paths for outputs. The synthetic and power commands reproduce their archived JSON. The timing command repeats a fixed input case. Its wall-clock values are local measurements. The 15–30 minute range is a staff planning estimate with a step-by-step basis in the archived record.

```sh
results_dir=$(mktemp -d)
python -B t11/controlled.py "$results_dir/controlled-results.json"
cmp "$results_dir/controlled-results.json" t11/controlled-results.json
python -B t11/power.py "$results_dir/power-benchmarks.json"
cmp "$results_dir/power-benchmarks.json" t11/power-benchmarks.json
python -B t11/expansion/benchmark_effort.py --repeats 10 > "$results_dir/human-effort.json"
```

To save the three exploratory analyses separately from the main replay, run the following commands. The main replay already checks each output against its frozen JSON. Optionally install Matplotlib to render figures with `--chart` for the comparison and narrowing scripts, or `--charts` for the joint prediction script.

```sh
python -B t11/transfer/compare_reviews.py "$results_dir/t11-comparability-analysis.json"
python -B t11/transfer/predict_review_outcomes.py "$results_dir/t11-prediction-and-comparability.json"
python -B t11/transfer/narrow_prediction_intervals.py "$results_dir/t11-narrower-intervals.json"
```

The CLEF development replay requires the original vote ZIP from [the archived replication release](https://doi.org/10.5281/zenodo.24543734). Both entry points verify the pinned SHA-256 `73db02ddd562aee6e2a0b359a9c85b2369cbf2716576d1f25beea228823c2edb`. The allocation experiment uses 80 replay draws per design. The manuscript counts development cases with a defined census gap and `0 < r1_misses <= advances / 4`.

```sh
clef_zip=/absolute/path/to/ensemble_screening_llm_data_v1.zip
python -B t11/clef_replay.py "$clef_zip" "$results_dir/clef"
cmp "$results_dir/clef/split.json" t11/clef-replay/split.json
cmp "$results_dir/clef/results.json" t11/clef-replay/results.json
python -B t11/expansion/pilot_allocation.py "$clef_zip" "$results_dir/allocation-development.json"
cmp "$results_dir/allocation-development.json" t11/expansion/allocation-development.json
```

## 5. Original-input and receipt verification

The public-archive reconstruction, raw receipt verification, and frozen-result replay require different inputs. The release contains report IDs, expert labels, review criteria, model votes, and compact receipts. The compact receipts carry votes, request hashes, usage and costs. Original request-body reconstruction requires the exact report titles and abstracts. Full provider receipt verification additionally requires the original response bodies and generation IDs.

The archive lock pins the public sources used to reconstruct the confirmatory frames, including the source labels and metadata. The downloader verifies each file's Git blob hash. Reconstructing the confirmatory frame also requires the original development and historical report-title files used by the overlap filter. Run the frame builder from a workspace with those full inputs. Verify the rebuilt frame against the original plan digest. The transfer lock records an additional candidate-bank digest. Rebuilding that frame requires its original candidate bank and archive inputs, as specified by `freeze_frames.py --help`. [Archive inputs](expansion/archive-inputs.json), [frame builder](expansion/prepare_frames.py), [transfer frame builder](transfer/freeze_frames.py)

```sh
archives_dir=$(mktemp -d)
python -B t11/expansion/restore_archives.py "$archives_dir" --fetch
python -B t11/expansion/prepare_frames.py \
  "$archives_dir" "$archives_dir/labels" "$archives_dir/metadata" "$archives_dir"
python -B - "$archives_dir/frames.json" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

plan = Path("t11/expansion/confirmatory-run/plan-original.json")
expected = json.loads(plan.read_text())["frames_sha256"]
observed = sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
if observed != expected:
    raise SystemExit(f"Frame digest mismatch. Expected {expected}, got {observed}.")
print(observed)
PY
```

With the original workspace available, the verification commands below rebuild request payloads and validate submitted votes, sample membership, issuance order and billed receipts. Run them from a copy of that workspace with the full frames, original plan and protocol files, original packet ledgers, and locked code. The release's reduced frames and compressed compact receipts are sufficient for Step 2. Retain the published locks when verifying historical runs. A fresh provider run can have different votes or costs.

```sh
primary=t11/expansion/confirmatory-run
python -B t11/expansion/verify_confirmatory.py "$primary/frames.json" "$primary"
python -B t11/transfer/verify.py t11/transfer/fresh-run
```
