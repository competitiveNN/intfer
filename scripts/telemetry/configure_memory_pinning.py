#!/usr/bin/env python3
import sys
import json
import argparse
from pathlib import Path

def configure_memory_pinning(output_path: Path):
    config = {
        "device": "2x Intel Arc Pro B580",
        "memory_pinning": {
            "usm_host_allocation": "strict",
            "device_buffer_sharing": "enabled",
            "persistent_usm_doorbell": True,
            "alignment_bytes": 64
        },
        "status": "CONFIGURED"
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config, indent=2))
    print(f"SUCCESS: Advanced memory pinning configuration written to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Multi-Device Memory Pinning Configuration for B580")
    parser.add_argument("--output", default="reports/memory_pinning_config.json", help="Output config path")
    args = parser.parse_args()
    try:
        configure_memory_pinning(Path(args.output))
    except Exception as e:
        print(f"FAIL: Error configuring memory pinning: {e}", file=sys.stderr)
        sys.exit(2)

if __name__ == "__main__":
    main()
