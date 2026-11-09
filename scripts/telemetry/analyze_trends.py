#!/usr/bin/env python3
import sys
import json
import argparse
import csv
import glob
import os
from pathlib import Path
from datetime import datetime
from collections import defaultdict

def parse_timestamp(ts_str):
    """Parse ISO timestamp string to datetime object."""
    try:
        return datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
    except Exception:
        return None

def read_csv_file(filepath):
    """Read CSV file and return list of dict rows."""
    rows = []
    with open(filepath, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

def read_jsonl_file(filepath):
    """Read JSONL file and return list of dict rows."""
    rows = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows

def read_telemetry_file(filepath):
    """Auto-detect format and read telemetry file."""
    if filepath.endswith('.csv'):
        return read_csv_file(filepath)
    elif filepath.endswith('.jsonl') or filepath.endswith('.json'):
        return read_jsonl_file(filepath)
    else:
        # Try to auto-detect
        try:
            return read_csv_file(filepath)
        except Exception:
            return read_jsonl_file(filepath)

def compute_trends(data_dir, pattern="*.csv"):
    """Compute trends across multiple telemetry files."""
    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not files:
        return {"error": f"No files matching {pattern} in {data_dir}"}

    # Aggregate data by stage
    stage_data = defaultdict(lambda: defaultdict(list))
    timestamps = []

    for filepath in files:
        try:
            rows = read_telemetry_file(filepath)
            if not rows:
                continue

            # Extract timestamp from first row or filename
            ts = None
            if rows and 'timestamp' in rows[0]:
                ts = parse_timestamp(rows[0]['timestamp'])
            if ts is None:
                # Try to extract from filename
                basename = os.path.basename(filepath)
                # Try common patterns
                for fmt in ['%Y%m%dT%H%M%S', '%Y-%m-%dT%H%M%S', '%Y%m%d_%H%M%S']:
                    try:
                        ts = datetime.strptime(basename.split('.')[0], fmt)
                        break
                    except ValueError:
                        continue
            if ts is None:
                ts = datetime.now()

            timestamps.append(ts)

            for row in rows:
                stage = int(row.get('stage', 0))
                role = row.get('role', f"stage_{stage}")

                # Numeric fields to track
                for field in ['gpu_count', 'load1', 'level_zero', 'opencl']:
                    val = row.get(field)
                    if val is not None:
                        try:
                            stage_data[stage][field].append((ts, float(val)))
                        except (ValueError, TypeError):
                            pass
        except Exception as e:
            print(f"WARN: Could not read {filepath}: {e}", file=sys.stderr)

    # Compute trends for each stage/field
    trends = {}
    for stage, fields in stage_data.items():
        trends[stage] = {}
        for field, values in fields.items():
            if len(values) < 2:
                trends[stage][field] = {"count": len(values), "trend": "insufficient_data"}
                continue

            values_sorted = sorted(values, key=lambda x: x[0])
            first_val = values_sorted[0][1]
            last_val = values_sorted[-1][1]
            min_val = min(v[1] for v in values)
            max_val = max(v[1] for v in values)
            avg_val = sum(v[1] for v in values) / len(values)

            # Simple linear trend
            if first_val != 0:
                pct_change = ((last_val - first_val) / first_val) * 100
            else:
                pct_change = 0.0

            if pct_change > 5:
                trend = "increasing"
            elif pct_change < -5:
                trend = "decreasing"
            else:
                trend = "stable"

            trends[stage][field] = {
                "count": len(values),
                "first": first_val,
                "last": last_val,
                "min": min_val,
                "max": max_val,
                "avg": avg_val,
                "pct_change": pct_change,
                "trend": trend
            }

    return {
        "files_analyzed": len(files),
        "date_range": {
            "start": min(timestamps).isoformat() if timestamps else None,
            "end": max(timestamps).isoformat() if timestamps else None
        },
        "stages": trends
    }

def format_trend_report(trends):
    """Format trends as human-readable report."""
    if "error" in trends:
        return f"ERROR: {trends['error']}"

    lines = [
        "=" * 60,
        " TELEMETRY HISTORICAL TREND ANALYSIS REPORT",
        "=" * 60,
        f"Files analyzed: {trends.get('files_analyzed', 0)}",
        f"Date range: {trends.get('date_range', {}).get('start', 'N/A')} to {trends.get('date_range', {}).get('end', 'N/A')}",
        "-" * 60
    ]

    for stage, fields in trends.get('stages', {}).items():
        lines.append(f"\nStage {stage}:")
        for field, data in fields.items():
            if isinstance(data, dict) and 'trend' in data:
                trend_symbol = {"increasing": "▲", "decreasing": "▼", "stable": "→", "insufficient_data": "?"}
                sym = trend_symbol.get(data['trend'], '?')
                lines.append(f"  {field}: {sym} {data['trend']} "
                             f"(first={data['first']:.2f}, last={data['last']:.2f}, "
                             f"min={data['min']:.2f}, max={data['max']:.2f}, "
                             f"avg={data['avg']:.2f}, change={data['pct_change']:+.1f}%)")
            else:
                lines.append(f"  {field}: {data}")

    lines.append("=" * 60)
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="Analyze historical trends in telemetry data.")
    parser.add_argument("--data-dir", required=True, help="Directory containing exported telemetry files (CSV/JSONL)")
    parser.add_argument("--pattern", default="*.csv", help="File pattern to match (default: *.csv)")
    parser.add_argument("--output", help="Output report file (default: stdout)")
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of formatted report")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"FAIL: Data directory not found: {args.data_dir}", file=sys.stderr)
        sys.exit(2)

    trends = compute_trends(args.data_dir, args.pattern)

    if args.json:
        output = json.dumps(trends, indent=2)
    else:
        output = format_trend_report(trends)

    if args.output:
        try:
            with open(args.output, 'w') as f:
                f.write(output)
            print(f"Report written to {args.output}")
        except Exception as e:
            print(f"FAIL: Could not write output: {e}", file=sys.stderr)
            sys.exit(2)
    else:
        print(output)

    sys.exit(0)

if __name__ == "__main__":
    main()