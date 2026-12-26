#!/usr/bin/env python3
"""Compare greedy MTP generation before and after restoring a real NemoChonk prompt."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.request


def archive(reports):
    components = ["parser", "renderer", "network", "storage", "scheduler"]
    lines = (
        f"Build {i} for {components[i % 5]} finished in {i * 71 % 251} seconds "
        f"with {i * 13 % 51} tests and {i % 3} warnings.\n"
        for i in range(reports)
    )
    return (
        "The project codename is Juniper. Here is an archive of unrelated build reports.\n"
        + "".join(lines)
        + "\nEnd of archive. State the project codename from the beginning, then write a Python function "
        "to merge overlapping intervals. Explain the algorithm, complexity and edge cases with three worked examples."
    )


def check(url, model, long_context, *, reference_only=False, profile_effort=False):
    # With the shipped template these lengths put a checkpoint four tokens before the end.
    reports, length, limit = (1685, 32768, 1536) if long_context else (212, 4096, 192)
    body = dict(model=model, messages=[dict(role="user", content=archive(reports))],
                temperature=0, seed=1, max_tokens=limit)
    if not profile_effort:
        body["reasoning_effort"] = "low"
    for turn in range(1 if reference_only else 3):
        body["cache_prompt"] = turn > 0
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as response:
            result = json.load(response)
        timings = result["timings"]
        cached = timings["cache_n"]
        assert cached + timings["prompt_n"] == length, timings
        assert cached == (length - 4 if turn else 0), timings
        drafts = timings["draft_n_accepted"], timings["draft_n"]
        assert drafts[0] > 0, timings
        choice = result["choices"][0]
        if long_context:
            assert choice["finish_reason"] == "stop" and choice["message"]["content"]
        print(f"Request {turn + 1}: {cached} cached tokens, {drafts[0]}/{drafts[1]} accepted", flush=True)
        if turn == 0:
            expected = choice["message"], drafts
        else:
            assert choice["message"] == expected[0], "Cached assistant message differs from full prefill"
            # A wrong boundary row can change proposals even when the text still matches.
            assert drafts == expected[1], (drafts, expected[1])
    return expected


def run(binary, args, model, *, reference_only=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen([binary, "--config", args.config, "--port", str(port)])
    try:
        for _ in range(100):
            if server.poll() is not None:
                raise RuntimeError("Router exited during startup")
            try:
                with urllib.request.urlopen(url + "/health", timeout=1):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Router did not start")
        return check(url, model, args.long, reference_only=reference_only, profile_effort=args.profile_effort)
    finally:
        server.terminate()
        server.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--long", action="store_true", help="Run the original 32K case to completion")
    parser.add_argument("--reference", type=Path, help="Compare full prefill with a previous binary")
    parser.add_argument("--profile-effort", action="store_true", help="Use the configured reasoning effort instead of low")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config.get("host") != "127.0.0.1":
        parser.error("Use a local NemoChonk config bound to 127.0.0.1")
    if args.reference and "binary" in config:
        parser.error("Remove the worker binary override to compare two different engines")
    model = next(name for name in config["models"] if name.startswith("nemochonk-"))
    if args.reference:
        reference = run(args.reference, args, model, reference_only=True)
    current = run(args.binary, args, model)
    if args.reference:
        assert current[0] == reference[0], "Full prefill changed the assistant message"
        assert current[1] == reference[1], "Full prefill changed the draft counts"


if __name__ == "__main__":
    main()
