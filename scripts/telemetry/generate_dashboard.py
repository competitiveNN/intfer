#!/usr/bin/env python3
import sys
import json
import argparse
from pathlib import Path

def generate_dashboard(metrics_path: Path, output_path: Path):
    with open(metrics_path, "r") as f:
        data = json.load(f)
    
    timestamp = data.get("timestamp", "N/A")
    pp_root = data.get("pp_root", "N/A")
    stages = data.get("stages", [])
    
    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>intfer 2x Intel Arc B580 - Telemetry Dashboard</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 20px; background: #0d1117; color: #c9d1d9; }}
        h1 {{ color: #58a6ff; border-bottom: 1px solid #30363d; padding-bottom: 10px; }}
        .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 20px; margin-bottom: 20px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
        th, td {{ border: 1px solid #30363d; padding: 12px; text-align: left; }}
        th {{ background: #21262d; color: #f0f6fc; }}
        tr:nth-child(even) {{ background: #1b222b; }}
        .badge {{ background: #238636; color: white; padding: 4px 8px; border-radius: 4px; font-size: 0.85em; }}
    </style>
</head>
<body>
    <h1>intfer Pipeline-Parallel Telemetry Dashboard</h1>
    <div class="card">
        <h3>Run Metadata</h3>
        <p><strong>Timestamp:</strong> {timestamp}</p>
        <p><strong>Pipeline Root:</strong> {pp_root}</p>
        <p><strong>Stage Count:</strong> {len(stages)}</p>
    </div>
    <div class="card">
        <h3>Per-Stage Hardware & Saturation Metrics</h3>
        <table>
            <tr>
                <th>Stage</th>
                <th>Role</th>
                <th>Device Index</th>
                <th>Load1</th>
                <th>Backends</th>
                <th>Status</th>
            </tr>
"""
    for st in stages:
        backends = st.get("backends", {})
        backend_str = ", ".join([f"{k}: {v}" for k, v in backends.items()]) if backends else "N/A"
        html += f"""
            <tr>
                <td>{st.get('stage', 0)}</td>
                <td>{st.get('role', 'unknown')}</td>
                <td>{st.get('device_idx', 0)}</td>
                <td>{st.get('load1', 'N/A')}</td>
                <td>{backend_str}</td>
                <td><span class="badge">ACTIVE</span></td>
            </tr>
"""
    html += """
        </table>
    </div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html)
    print(f"SUCCESS: Generated HTML telemetry dashboard at {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Generate Operator HTML Telemetry Dashboard")
    parser.add_argument("--metrics", required=True, help="Input metrics JSON file")
    parser.add_argument("--output", default="reports/telemetry_dashboard.html", help="Output HTML file")
    args = parser.parse_args()
    
    try:
        generate_dashboard(Path(args.metrics), Path(args.output))
    except Exception as e:
        print(f"FAIL: Error generating telemetry dashboard: {e}", file=sys.stderr)
        sys.exit(2)

if __name__ == "__main__":
    main()
