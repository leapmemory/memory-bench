#!/usr/bin/env python3
"""LoCoMo ingest: load LoCoMo conversations into LeapMemory tenants.

One tenant per conversation: locomo_conv_0 ... locomo_conv_9. Both
speakers are forwarded as role=user with a stable speaker_id (lowercased
first name), the org-demo pattern, so "When did Caroline ..." questions
can attribute facts to the right person. Image turns carry their caption
inline. Ingest always starts clean: the tenant is hard-deleted and
recreated, so a rerun can never double-ingest.

Usage:
  python3 ingest.py --conv 0 --max-turns 5   # smoke test, ~$0.25
  python3 ingest.py --conv 0                 # one conversation
  python3 ingest.py --all                    # all ten
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import requests
from dotenv import load_dotenv

load_dotenv(override=True)

DATA = os.path.join(os.path.dirname(__file__), "data", "locomo10.json")


def env(name):
    v = os.environ.get(name)
    if not v:
        sys.exit(f"missing env var: {name}")
    return v


def lm_request(method, path, body=None):
    r = requests.request(
        method,
        f"{env('LM_API_URL')}{path}",
        headers={"Authorization": f"Bearer {env('LM_API_KEY')}"},
        json=body,
        timeout=180,
    )
    d = r.json()
    if not d.get("success"):
        sys.exit(f"LM error on {path}: {d.get('code')}: {d.get('message')}")
    return d["data"]


def parse_session_dt(s):
    """'1:56 pm on 8 May, 2023' -> aware datetime (UTC assumed)."""
    dt = datetime.strptime(s.strip(), "%I:%M %p on %d %B, %Y")
    return dt.replace(tzinfo=timezone.utc)


def conv_turns(sample):
    """Flatten one LoCoMo conversation to LM batch turns, session order."""
    conv = sample["conversation"]
    nums = sorted(
        int(k.split("_")[1])
        for k in conv
        if k.startswith("session_") and not k.endswith("_date_time")
    )
    turns = []
    for n in nums:
        base = parse_session_dt(conv[f"session_{n}_date_time"])
        for i, t in enumerate(conv[f"session_{n}"]):
            text = t["text"]
            cap = t.get("blip_caption")
            if cap:
                text = f"{text} [shares a photo: {cap}]"
            turns.append({
                "role": "user",
                "speaker_id": t["speaker"].strip().lower(),
                "content": text,
                "ts": (base + timedelta(seconds=30 * i)).isoformat(),
            })
    return turns


def recreate_tenant(tenant):
    requests.delete(
        f"{env('LM_API_URL')}/v1/tenants/{tenant}?hard=true",
        headers={"Authorization": f"Bearer {env('LM_API_KEY')}"},
        timeout=30,
    )
    lm_request("POST", "/v1/tenants", {"tenant_id": tenant})
    print(f"tenant {tenant} recreated clean")


def ingest(tenant, turns):
    for i in range(0, len(turns), 100):
        batch = turns[i : i + 100]
        lm_request("POST", f"/v1/tenants/{tenant}/turns/batch", {"turns": batch})
        print(f"  ingested {i + len(batch)}/{len(turns)} turns")


def wait_indexed(tenant):
    interval = int(os.environ.get("BENCH_POLL_INTERVAL_SECONDS", "10"))
    ceiling = int(os.environ.get("BENCH_POLL_CEILING_SECONDS", "3600"))
    start = time.time()
    last = None
    while True:
        s = lm_request("GET", f"/v1/tenants/{tenant}/turns/status")
        state = (s["indexed"], s["pending"], s["failed"], s["total"])
        if state != last:
            print(
                f"  indexed {s['indexed']}/{s['total']} "
                f"(pending {s['pending']}, failed {s['failed']})"
            )
            last = state
        if s["indexed"] == s["total"]:
            print(f"  digestion complete in {int(time.time() - start)}s")
            return
        if time.time() - start > ceiling:
            sys.exit(
                f"digestion did not finish within {ceiling}s: "
                f"indexed {s['indexed']}/{s['total']}, "
                f"failed ids: {s['failed_ids']}"
            )
        time.sleep(interval)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--conv", type=int, help="conversation index 0-9")
    g.add_argument("--all", action="store_true", help="ingest all ten")
    ap.add_argument("--max-turns", type=int, help="truncate for smoke tests")
    args = ap.parse_args()

    data = json.load(open(DATA))
    idxs = range(len(data)) if args.all else [args.conv]

    for idx in idxs:
        turns = conv_turns(data[idx])
        if args.max_turns:
            turns = turns[: args.max_turns]
        tenant = f"locomo_conv_{idx}"
        print(f"\nconv {idx}: {len(turns)} turns -> {tenant}")
        recreate_tenant(tenant)
        ingest(tenant, turns)
        wait_indexed(tenant)


if __name__ == "__main__":
    main()