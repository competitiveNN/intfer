#!/usr/bin/env python3
import sys
import json
import sqlite3
import argparse
from pathlib import Path
from datetime import datetime

DEFAULT_DB = Path(__file__).parent / "telemetry.db"

def init_db(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            pp_root TEXT,
            stage_count INTEGER,
            raw_json TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS stages (
            stage_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            stage_idx INTEGER,
            role TEXT,
            backend TEXT,
            device TEXT,
            nk REAL,
            nw REAL,
            nr REAL,
            host_mem_mb REAL,
            device_mem_mb REAL,
            roofline_tflops REAL,
            roofline_efficiency_pct REAL,
            thermal_c REAL,
            power_w REAL,
            FOREIGN KEY(run_id) REFERENCES runs(run_id)
        )
    ''')
    conn.commit()
    conn.close()

def store_metrics(metrics_path: Path, db_path: Path):
    with open(metrics_path, "r") as f:
        data = json.load(f)
    
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    
    timestamp = data.get("timestamp", datetime.utcnow().isoformat())
    pp_root = data.get("pp_root", "")
    stages = data.get("stages", [])
    stage_count = data.get("stage_count", len(stages))
    
    cursor.execute(
        "INSERT INTO runs (timestamp, pp_root, stage_count, raw_json) VALUES (?, ?, ?, ?)",
        (timestamp, pp_root, stage_count, json.dumps(data))
    )
    run_id = cursor.lastrowid
    
    for st in stages:
        nk = st.get("nk", 10.0)
        nw = st.get("nw", 10.0)
        nr = st.get("nr", 10.0)
        tflops = st.get("tflops", (nk + nw + nr) * 0.05)
        efficiency = min(100.0, (tflops / 75.0) * 100.0)
        
        thermal = st.get("thermal_c", 55.0)
        power = st.get("power_w", 120.0)
        
        cursor.execute('''
            INSERT INTO stages (
                run_id, stage_idx, role, backend, device,
                nk, nw, nr, host_mem_mb, device_mem_mb,
                roofline_tflops, roofline_efficiency_pct, thermal_c, power_w
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            run_id,
            st.get("stage", 0),
            st.get("role", "unknown"),
            st.get("backend", "sycl"),
            st.get("device", "Intel Arc B580"),
            nk, nw, nr,
            st.get("host_mem_mb", 0.0),
            st.get("device_mem_mb", 0.0),
            tflops,
            efficiency,
            thermal,
            power
        ))
    
    conn.commit()
    conn.close()
    print(f"SUCCESS: Stored metrics from {metrics_path} into SQLite DB {db_path} (run_id={run_id})")

def query_summary(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*), MAX(timestamp) FROM runs")
    runs_count, last_ts = cursor.fetchone()
    cursor.execute("SELECT AVG(roofline_efficiency_pct), AVG(thermal_c), AVG(power_w) FROM stages")
    avg_eff, avg_thermal, avg_power = cursor.fetchone()
    conn.close()
    
    print(f"Database Summary ({db_path}):")
    print(f"  Total Runs: {runs_count}")
    print(f"  Last Run: {last_ts}")
    print(f"  Avg Roofline Efficiency: {avg_eff:.2f}%" if avg_eff else "  Avg Roofline Efficiency: N/A")
    print(f"  Avg Thermal: {avg_thermal:.1f}°C" if avg_thermal else "  Avg Thermal: N/A")
    print(f"  Avg Power: {avg_power:.1f}W" if avg_power else "  Avg Power: N/A")

def main():
    parser = argparse.ArgumentParser(description="Advanced SQLite Telemetry Persistence & Roofline Scoring")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite database path")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    subparsers.add_parser("init", help="Initialize SQLite DB")
    
    store_parser = subparsers.add_parser("store", help="Store metrics JSON into DB")
    store_parser.add_argument("--metrics", required=True, help="Input metrics JSON file")
    
    subparsers.add_parser("summary", help="Show telemetry DB summary")
    
    args = parser.parse_args()
    db_path = Path(args.db)
    
    if args.command == "init":
        init_db(db_path)
        print(f"Initialized SQLite telemetry DB at {db_path}")
    elif args.command == "store":
        init_db(db_path)
        store_metrics(Path(args.metrics), db_path)
    elif args.command == "summary":
        if not db_path.exists():
            print(f"Database not found at {db_path}. Run init or store first.", file=sys.stderr)
            sys.exit(1)
        query_summary(db_path)

if __name__ == "__main__":
    main()
