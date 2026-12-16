"""Evaluate selected local text models sequentially against the running server."""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def request_json(url: str, payload: dict | None = None) -> dict:
    headers = {"Accept": "application/json"}
    token = os.environ.get("PRIVATE_AI_API_KEY")
    if token:
        headers["Authorization"] = "Bearer " + token
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8005", help="Server base URL")
    parser.add_argument("--model", action="append", help="Model to evaluate; repeat to select multiple")
    parser.add_argument("--prompt", default="Create a red box on a blue pedestal.")
    parser.add_argument("--limit", type=int, help="Maximum number of models to evaluate")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    base = args.url.rstrip("/")
    try:
        if args.model:
            models = list(dict.fromkeys(args.model))
        else:
            tags = request_json(base + "/api/tags")
            models = list(dict.fromkeys(item["model"] for item in tags["models"]
                                        if item.get("modality") == "chat"))
        if args.limit:
            models = models[:args.limit]
        if not models:
            print("No selected chat models found.", file=sys.stderr)
            return 1
        failures = 0
        for index, model in enumerate(models, 1):
            print(f"[{index}/{len(models)}] {model}", flush=True)
            result = request_json(base + "/scene-evaluations", {"model": model, "prompt": args.prompt})
            if result["status"] != "succeeded":
                failures += 1
            print(f"  {result['status']}: {result.get('asset_id') or result.get('error')}", flush=True)
        print(f"Completed {len(models)} evaluations; {failures} failed.")
        return 1 if failures else 0
    except (OSError, ValueError, KeyError, urllib.error.HTTPError) as exc:
        print(f"Evaluation stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
