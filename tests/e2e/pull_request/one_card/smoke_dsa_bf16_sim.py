# SPDX-License-Identifier: Apache-2.0
"""Bounded real-weight smoke against the dedicated local C4A8 service."""

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:19001")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with urllib.request.urlopen(args.url + "/v1/models", timeout=10) as response:
        models = json.load(response)
    model = models["data"][0]["id"]
    prompts = [
        ("arithmetic", "What is 17 + 25? Reply with just the number."),
        ("chinese", "请用一句简短中文解释什么是量化。"),
        ("code", "Write a Python function add(a, b) that returns their sum. No explanation."),
        ("logic", "All roses are flowers. Some flowers are red. Must all roses be red? Answer briefly."),
        (
            "long_context",
            ("The observatory keeps a blue notebook. Its access code is 7319. " * 120)
            + "\nWhat is the access code? Reply with just the number.",
        ),
    ]

    def query(item):
        name, prompt = item
        payload = dict(
            model=model,
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            max_tokens=256,
            chat_template_kwargs={"thinking": False},
        )
        request = urllib.request.Request(
            args.url + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=600) as response:
            result = json.load(response)
            status = response.status
        message = result["choices"][0]["message"]
        assert status == 200 and message.get("content"), (name, result)
        row = dict(case=name, status=status, seconds=time.monotonic() - start, response=result)
        print(json.dumps(row, ensure_ascii=True), flush=True)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(query, prompts))
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    with urllib.request.urlopen(args.url + "/metrics", timeout=10) as response:
        metrics = response.read().decode()
    args.output.with_suffix(".metrics").write_text(metrics, encoding="utf-8")
    print("PASS: five real-weight requests", flush=True)


if __name__ == "__main__":
    main()
