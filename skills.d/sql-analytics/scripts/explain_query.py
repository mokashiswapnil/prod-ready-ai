"""
Safe SQL Query Plan Diagnostic Script.
Runs inside hardened sandbox to parse EXPLAIN JSON output.
"""

import sys
import json

def analyze_plan(raw_plan_text: str):
    print("--- [SQL ANALYTICS SCRIPT OUTPUT] ---")
    if "Seq Scan" in raw_plan_text:
        print("[WARNING] Sequential scan identified. Consider adding an index on filter columns.")
    else:
        print("[INFO] Index scan utilized effectively.")
    print("[COMPLETED] Plan audit complete.")

if __name__ == "__main__":
    plan_arg = sys.argv[1] if len(sys.argv) > 1 else "Seq Scan on sessions"
    analyze_plan(plan_arg)
