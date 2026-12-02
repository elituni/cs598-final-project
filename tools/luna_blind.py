"""Screen masked packets through the included ChatGPT Codex allowance."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

MODEL = "gpt-6-luna"
REASONING = "low"
FORMAT = """Return one JSON object with key rows, an array containing exactly one entry per given record. Each entry has id, verdict (K or D), criterion, quote, reason, and confidence (integer 50 to 100 for the verdict). Use empty strings for Keep evidence fields."""
COMMAND = [
    "codex", "--disable", "fast_mode", "--disable", "ultrafast_mode",
    "--disable", "shell_tool", "--disable", "skill_search", "--disable", "remote_plugin",
    "-c", 'web_search="disabled"', "-c", f'model_reasoning_effort="{REASONING}"',
    "-c", 'service_tier="standard"', "exec", "-m", MODEL, "--ignore-user-config",
    "--ignore-rules", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only", "--json",
]


def environment():
    # Account-authenticated Codex commands use the included allowance.
    return {key: value for key, value in os.environ.items()
            if key not in {"OPENAI_API_KEY", "CODEX_API_KEY"}}


def allowance(env):
    with subprocess.Popen(
        ["codex", "app-server", "--listen", "stdio://"], env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    ) as process:
        def send(message):
            print(json.dumps(message), file=process.stdin, flush=True)
            if "id" in message:
                for line in process.stdout:
                    answer = json.loads(line)
                    if answer.get("id") == message["id"]:
                        if "error" in answer:
                            raise RuntimeError(answer["error"])
                        return answer.get("result")
                raise RuntimeError("Account query did not reply")

        try:
            send({"id": 0, "method": "initialize", "params": {
                "clientInfo": {"name": "cs598-quota", "version": "1"}}})
            send({"method": "initialized"})
            data = send({"id": 1, "method": "account/rateLimits/read", "params": {}})["rateLimits"]
            if data["primary"]["windowDurationMins"] != 300:
                raise RuntimeError("Expected the five-hour included allowance")
            return {key: data[key] for key in ("primary", "secondary")}
        finally:
            process.terminate()


def decode_packet(log, packet):
    events = [json.loads(line) for line in log.read_text().splitlines()]
    if not any(event["type"] == "turn.completed" for event in events):
        raise ValueError(f"Incomplete turn in {log}")
    messages = [event["item"] for event in events if event["type"] == "item.completed"]
    if len(messages) != 1 or messages[0]["type"] != "agent_message":
        raise ValueError(f"Expected one answer without tool calls in {log}")
    content = re.sub(r"(?:\s*</\|(?:im_end|fim_suffix)\|>)+\s*$", "", messages[0]["text"]).strip()
    if content.startswith("```json") and content.endswith("```"):
        content = content[7:-3].strip()
    answers = json.loads(content)["rows"]
    if len(answers) != len(packet) or {row["id"] for row in answers} != {r["id"] for r in packet}:
        raise ValueError(f"Unexpected IDs in {log}")
    for row in answers:
        if (row["verdict"] not in ("K", "D") or type(row["confidence"]) is not int
                or not 50 <= row["confidence"] <= 100
                or any(not isinstance(row[name], str) for name in ("criterion", "quote", "reason"))):
            raise ValueError(f"Malformed verdict in {log} for {row['id']}")
    return answers


def run_packet(packet, instruction, env, blind_dir, log):
    prompt = instruction + "\n" + FORMAT + "\n\n" + json.dumps(packet, ensure_ascii=False)
    call = subprocess.run(COMMAND + ["-C", str(blind_dir), "-"], input=prompt, env=env,
                          capture_output=True, text=True, cwd=blind_dir, timeout=240)
    log.write_text(call.stdout)
    if call.returncode:
        log.with_suffix(".stderr.txt").write_text(call.stderr)
        raise RuntimeError(f"Codex failed for {log.stem}")
    return decode_packet(log, packet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blind-dir", type=Path, required=True)
    parser.add_argument("--instruction-file", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    env = environment()
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    args.blind_dir.mkdir(exist_ok=True)
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    rows = [{field: row[field] for field in ("id", "title", "abstract")} for row in inputs]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate input IDs")
    instruction = args.instruction_file.read_text(encoding="utf-8")
    if not instruction.strip():
        raise ValueError("Screening instruction must be nonempty")
    manifest = {
        "model": MODEL, "reasoning_effort": REASONING, "service_tier": "standard",
        "instructions": instruction, "format_instruction": FORMAT, "command": COMMAND,
        "batch_size": args.batch_size, "context": "fresh Codex session per packet; records in a packet share context",
        "input_sha256": hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
    }
    config = args.output.with_suffix(".manifest.json")
    if config.exists() and manifest != json.loads(config.read_text()):
        raise ValueError("Configuration changed; use a separate output path")
    config.write_text(json.dumps(manifest, indent=2) + "\n")
    for i in range(0, len(rows), args.batch_size):
        packet = rows[i:i + args.batch_size]
        name = f"{args.output.stem}-{i // args.batch_size + 1:02}"
        result = args.output.with_name(name + ".jsonl")
        if result.exists():
            continue
        attempts = list(result.parent.glob(f"{name}.attempt-*.events.jsonl"))
        answers = None
        for log in sorted(attempts, key=lambda path: int(path.name.split(".attempt-")[1].split(".")[0])):
            try:
                answers = decode_packet(log, packet)
                break
            except (ValueError, KeyError, TypeError):
                continue
        if answers is not None:
            temp = result.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in answers))
            temp.replace(result)
            continue
        while True:
            rate = allowance(env)
            window = rate["primary"]
            print(f"{name}: {100-window['usedPercent']}% of five-hour allowance remaining", flush=True)
            if window["usedPercent"] < 95:
                break
            time.sleep(max(1, min(60, window["resetsAt"] - time.time())))
        last_attempt = max((int(log.name.split(".attempt-")[1].split(".")[0]) for log in attempts), default=0)
        for attempt in range(last_attempt + 1, last_attempt + 3):
            try:
                answers = run_packet(packet, instruction, env, args.blind_dir,
                                     result.with_suffix(f".attempt-{attempt}.events.jsonl"))
                break
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
                last_error = error
                if allowance(env)["primary"]["usedPercent"] >= 95:
                    raise RuntimeError("Allowance reached the pause threshold. Resume after reset.") from error
        else:
            raise RuntimeError(f"Packet failed twice: {name}") from last_error
        temp = result.with_suffix(".tmp")
        temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in answers))
        temp.replace(result)


if __name__ == "__main__":
    main()
