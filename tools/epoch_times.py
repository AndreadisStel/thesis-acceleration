"""Per-epoch timing from an MLflow SQLite store.

Usage:
  python epoch_times.py                      # latest run in outputs/mlflow.db
  python epoch_times.py --list               # list recent runs
  python epoch_times.py --run <run_uuid>     # a specific run (prefix is enough)
  python epoch_times.py --db path/to/mlflow.db --key train/loss --windows 23040
"""
import argparse
import sqlite3
import statistics
from datetime import datetime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="outputs/mlflow.db")
    ap.add_argument("--key", default="train/loss", help="metric logged once per epoch")
    ap.add_argument("--run", help="run_uuid or prefix (default: latest run)")
    ap.add_argument("--list", action="store_true", help="list the 10 most recent runs")
    ap.add_argument("--windows", type=int, default=23040, help="training windows per epoch")
    args = ap.parse_args()

    c = sqlite3.connect(args.db)

    if args.list:
        rows = c.execute(
            "SELECT run_uuid, name, start_time, status FROM runs ORDER BY start_time DESC LIMIT 10"
        ).fetchall()
        for uuid, name, start, status in rows:
            batch = c.execute(
                "SELECT value FROM params WHERE run_uuid=? AND key LIKE '%batch%' LIMIT 1", (uuid,)
            ).fetchone()
            when = datetime.fromtimestamp(start / 1000).strftime("%Y-%m-%d %H:%M")
            print(f"{uuid[:8]}  {when}  {status:<9}  batch={batch[0] if batch else '?':<5}  {name}")
        return

    if args.run:
        run = c.execute(
            "SELECT run_uuid FROM runs WHERE run_uuid LIKE ? ORDER BY start_time DESC LIMIT 1",
            (args.run + "%",),
        ).fetchone()
    else:
        run = c.execute(
            "SELECT r.run_uuid FROM runs r JOIN metrics m ON m.run_uuid = r.run_uuid "
            "WHERE m.key = ? ORDER BY r.start_time DESC LIMIT 1",
            (args.key,),
        ).fetchone()
    if not run:
        raise SystemExit("No matching run found. Try --list.")
    uuid = run[0]

    rows = c.execute(
        "SELECT step, timestamp FROM metrics WHERE run_uuid=? AND key=? ORDER BY step",
        (uuid, args.key),
    ).fetchall()
    if len(rows) < 3:
        raise SystemExit(f"Run {uuid[:8]} has {len(rows)} epochs logged; need at least 3.")

    times = [(t2 - t1) / 1000 for (_, t1), (_, t2) in zip(rows, rows[1:])]
    for (step, _), t in zip(rows[1:], times):
        print(f"epoch {step}: {t:.1f} s")

    med = statistics.median(times)
    print(f"\nrun {uuid[:8]}: {len(times)} epoch intervals, median {med:.1f} s/epoch, "
          f"~{args.windows / med:.0f} windows/s (incl. validation)")


if __name__ == "__main__":
    main()
