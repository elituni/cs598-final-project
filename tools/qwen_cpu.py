"""Run a stateless local Qwen reviewer through its GGUF chat template."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from urllib.request import Request, urlopen


SETTINGS = dict(n_predict=1, n_probs=2, post_sampling_probs=True,
                temperature=1.0, top_k=0, top_p=1.0, min_p=0.0,
                seed=714, grammar='root ::= "K" | "D"', cache_prompt=True)
TEMPLATE_SETTINGS = {"enable_thinking": False}


def request(port, endpoint, payload):
    req = Request(f"http://127.0.0.1:{port}/{endpoint}", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        return json.load(response)


def read_inputs(paths):
    return [row for path in paths for row in json.loads(path.read_text())]


def native_prompt(port, instruction, row):
    content = f"{instruction}\n\nTitle: {row['title']}\nAbstract: {row['abstract']}"
    return request(port, "apply-template", {
        "messages": [{"role": "user", "content": content}],
        "chat_template_kwargs": TEMPLATE_SETTINGS,
    })["prompt"]


def score(port, instruction, row, token_ids):
    started = time.monotonic()
    prompt = native_prompt(port, instruction, row)
    if not prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
        raise ValueError("Expected the model's native non-thinking assistant prefix")
    # Add a stable answer cue so the grammar competes between bare K and D token IDs.
    result = request(port, "completion", dict(SETTINGS, prompt=prompt + "Answer:"))
    top = result["completion_probabilities"][0]["top_probs"]
    probabilities = {token["id"]: token["prob"] for token in top}
    distribution = {letter: probabilities.get(token, 0.0) for letter, token in token_ids.items()}
    if result["content"] not in token_ids or result.get("truncated"):
        raise ValueError(f"Unexpected completion for {row['id']}: {result['content']!r}")
    if not math.isclose(sum(distribution.values()), 1.0, abs_tol=1e-5):
        raise ValueError(f"Incomplete label distribution for {row['id']}: {top}")
    verdict = "D" if distribution["D"] > distribution["K"] else "K"
    return {"id": row["id"], "verdict": verdict, "confidence": distribution[verdict],
            "label_probabilities": distribution, "sampled_token": result["content"],
            "timings": result["timings"], "seconds": time.monotonic() - started,
            "prompt_tokens": result["tokens_evaluated"], "output_tokens": result["tokens_predicted"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--instruction-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_inputs(args.inputs)
    if args.ids:
        selected = set(json.loads(args.ids.read_text()))
        rows = [row for row in rows if row["id"] in selected]
        if len(rows) != len(selected):
            raise ValueError("Selection does not match masked inputs")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate input IDs")
    instruction = args.instruction_file.read_text(encoding="utf-8").strip()
    if not instruction:
        raise ValueError("Screening instruction must be nonempty")
    token_ids = {}
    for letter in "KD":
        tokens = request(args.port, "tokenize", {"content": letter, "add_special": False})["tokens"]
        if len(tokens) != 1:
            raise ValueError(f"{letter} must be a single token")
        token_ids[letter] = tokens[0]
    manifest_path = args.output.with_suffix(".manifest.json")
    runtime = json.loads(Path(__file__).with_name("qwen-cpu-runtime.json").read_text())
    manifest = {
        **runtime,
        "prompt_version": "review-criteria-file",
        "instruction": instruction,
        "chat_template": "GGUF native Jinja, reasoning off",
        "chat_template_kwargs": TEMPLATE_SETTINGS, "answer_prefix": "Answer:",
        "token_ids": token_ids, "settings": SETTINGS,
        "confidence": "post-grammar token probability of argmax verdict, not a calibrated correctness estimate",
        "inputs_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "input_count": len(rows),
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Configuration changed; use a separate output path")
    else:
        if args.output.exists():
            raise ValueError("Output has no configuration manifest")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    seen = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            row = json.loads(line)
            if row["id"] in seen:
                raise ValueError("Duplicate saved prediction")
            seen.add(row["id"])
    if not seen <= {row["id"] for row in rows}:
        raise ValueError("Saved predictions differ from the selected records")
    with args.output.open("a") as output:
        for row in rows:
            if row["id"] in seen:
                continue
            answer = score(args.port, instruction, row, token_ids)
            print(json.dumps(answer), file=output, flush=True)
            print(f"{row['id']} {answer['verdict']} {answer['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
