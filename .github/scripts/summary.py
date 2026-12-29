"""Write per-stage timings from the demo's JSON output as a Markdown table."""
import json
import os
import sys

print(f"One GitHub-hosted machine, {os.cpu_count()} CPUs. Serial times are one-core estimates.\n")
for path in sys.argv[1:]:
    with open(path) as f:
        result = json.load(f)
    print(f"### {path}\n\n| Stage | Serial estimate (s) | Ray (s) | Speedup |\n|---|---|---|---|")
    for stage, t in result["timing_s"].items():
        serial, ray_s = t["serial_estimate"], t["ray"]
        if serial is None:
            print(f"| {stage} | - | {ray_s:.1f} | - |")
        else:
            print(f"| {stage} | {serial:.1f} | {ray_s:.1f} | {serial / ray_s:.1f}x |")
    print(f"\nTotal: {result['total_s']:.0f} s\n")
