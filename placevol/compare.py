"""Build the three-disk fixture workload and run both policies end to end.

The layout is built while all three disks are healthy; afterwards `slow-1`
degrades (health 0.6) and the migration pass runs, then it dies outright.

Usage:
    python3 -m placevol.compare           # human-readable report
    python3 -m placevol.compare --json    # machine-readable report

The scenario ships three simulated disks:

  fast-1  1 GiB, 900 MiB/s reads and writes, healthy
  mid-1   1 GiB, 500 MiB/s reads and writes, healthy
  slow-1  512 MiB, 200 MiB/s reads, 180 MiB/s writes

Fourteen fixtures across three groups: many tiny control files that pack onto a
single disk, medium files big enough to be worth splitting, and two large
assets that dominate any migration.  The harness reports, for each policy,
write time, migration time under shared bandwidth, and what remains readable
after the degrading source disk is assumed dead.
"""

import argparse
import hashlib
import json
import sys

from .config import DeviceSpec, FileSpec, Scenario, MiB
from .planner import plan
from .executor import write_layout, run_migrations, completed_by
from .reconcile import degraded, plan_rescue
from .audit import (apply_moves, after_failure, materialise, verify_layout)

DEAD_FROM = "slow-1"


def build_scenario(replicate: int = 1) -> Scenario:
    devices = [
        DeviceSpec("fast-1", 1024 * MiB, 900 * MiB, 900 * MiB),
        DeviceSpec("mid-1", 1024 * MiB, 500 * MiB, 500 * MiB),
        DeviceSpec("slow-1", 512 * MiB, 200 * MiB, 180 * MiB),
    ]
    files = []
    # Batch 1: control-plane fixtures, small enough to share one drop.
    for i in range(8):
        files.append(FileSpec(f"ctl-{i:02d}.bin", (12 + i * 7) * 1024,
                              group="control"))
    # Batch 2: mid-size artefacts that stripe nicely.
    files += [
        FileSpec("report-q1.bin", 24 * MiB, priority=True, group="artefacts"),
        FileSpec("report-q2.bin", 18 * MiB, group="artefacts"),
        FileSpec("index.bin", 40 * MiB, priority=True, group="artefacts"),
        FileSpec("cache.bin", 12 * MiB, group="artefacts"),
    ]
    # Batch 3: a large archive and a hot-priority video master.
    files += [
        FileSpec("archive.bin", 180 * MiB, group="bulk"),
        FileSpec("master.bin", 150 * MiB, priority=True, group="bulk"),
    ]
    return Scenario(
        devices=devices,
        files=files,
        stripe_bytes=8 * MiB,
        replicate=replicate,
        lane_bps=48 * MiB,
        max_lanes_per_device=6,
        target_load=0.85,
        name="three-disk",
    )


def fixtures_for(scenario: Scenario, seed: int = 7) -> dict:
    """Deterministic binary fixtures; content never matters, identity does.

    Every file gets a SHA-256-derived stream seeded by name, so two fixtures of
    the same size are never byte-identical (which would hide a mix-up).
    """
    out = {}
    for f in sorted(scenario.files, key=lambda x: x.name):
        block = hashlib.sha256(f"{seed}:{f.name}".encode()).digest()
        reps = f.size // len(block) + 1
        out[f.name] = (block * reps)[:f.size]
    return out


def run(policy: str, scenario: Scenario, fixtures: dict,
        *, replicate: int, foreground_share: float = 0.2,
        failure_at: float = 1.0) -> dict:
    """Plan, write, migrate, then audit a failure of the degrading source.

    The layout is built while all three disks are healthy.  `slow-1` then
    degrades to health 0.6, triggering migration, and finally it dies outright.
    """
    p = plan(scenario, policy)
    store = materialise(p, fixtures)
    problems = verify_layout(p, store, fixtures)
    summary = {
        "files": len(scenario.files),
        "total_bytes": sum(f.size for f in scenario.files),
        "stripe_blocks": sum(
            len({e.block for e in pl.extents}) for pl in p.placements.values()),
        "devices_used": sorted({e.device for e in p.extents()}),
        "largest_file_on_devices": max(
            (len(pl.device_bytes()) for pl in p.placements.values()), default=0),
    }

    write = write_layout(p)
    degraded_scenario = scenario.with_health({DEAD_FROM: 0.6})
    bad = degraded(degraded_scenario)
    rescue = plan_rescue(p, bad)
    # Ordinary write traffic that keeps arriving while migration runs, as a
    # fraction of one second of each healthy device's interface.  It is queued
    # ahead of migrations, so a busy disk delays the rescue it hosts.
    foreground = {
        d.name: int(d.write_bps * d.health * foreground_share)
        for d in degraded_scenario.devices if d.name not in bad
    }
    migrate = run_migrations(p, rescue.moves, foreground_bytes=foreground,
                             scenario=degraded_scenario)

    # The source disk dies while migration is still running.  Only moves that
    # finished before the disk drops out are durable; in-flight data is gone.
    deadline = migrate.makespan * failure_at
    done = completed_by(migrate, deadline)
    store_after = _apply(store, done, fixtures)
    report_after = after_failure(p, store_after, fixtures, [DEAD_FROM])
    # What a straight failure would have cost without migration.
    report_before = after_failure(p, store, fixtures, [DEAD_FROM])

    total = sum(f.size for f in scenario.files)
    return {
        "policy": policy,
        "replicate": replicate,
        "layout": summary,
        "stripe_bytes": scenario.stripe_bytes,
        "write_s": round(write.makespan, 3),
        "layout_problems": problems,
        "moved_bytes": rescue.bytes_to_move,
        "durable_bytes": sum(m.length for m in done),
        "failure_at_s": round(deadline, 3),
        "moved_files": sorted({m.file for m in rescue.moves}),
        "endangered": sorted(rescue.endangered),
        "redundant": sorted(rescue.redundant),
        "blocked": sorted(rescue.blocked),
        "migration_s": round(migrate.makespan, 3),
        "migration_overlap": _overlap(migrate),
        "before_failure": _failure_summary(report_before, total),
        "after_failure": _failure_summary(report_after, total),
        "stranded_bytes_on_dead": sum(
            b.length for b in store.blocks if b.device == DEAD_FROM),
        "foreground_bytes": foreground,
        "after_failure_detail": [
            {
                "name": f.name,
                "size": f.size,
                "readable": f.readable_bytes,
                "lost": f.lost_bytes,
                "missing_blocks": len(f.missing_blocks),
            }
            for f in sorted(report_after.files, key=lambda f: -f.size)
        ],
        "bytes_written": {
            name: info["write_bytes"]
            for name, info in write.per_device().items()
        },
    }


def _apply(store, moves, fixtures):
    """A completed-migration view of the store; failed devices are still there
    so `after_failure` can decide what their loss costs."""
    copy = type(store)(store.scenario, list(store.blocks), dict(store.contents))
    apply_moves(copy, moves, fixtures)
    return copy


def _overlap(window) -> float:
    """Seconds when both a read and a write channel on some device were busy."""
    return round(max((min(c.read_free, c.write_free)
                      for c in window.clocks.values()), default=0.0), 3)


def _failure_summary(report, total: int) -> dict:
    return {
        "readable_bytes": report.total_readable,
        "lost_bytes": report.total_lost,
        "readable_pct": round(100.0 * report.total_readable / total, 1),
        "lost_files": sorted(f.name for f in report.lost_files),
        "partial_files": sorted(f.name for f in report.partial_files),
        "intact_files": len(report.intact_files),
    }


def file_table(result: dict) -> str:
    """Per-file readable/lost bytes after the source disk dies."""
    rows = [("file", "size", "readable", "lost", "missing blocks")]
    for f in result["after_failure_detail"]:
        rows.append((f["name"], _kb(f["size"]), _kb(f["readable"]),
                     _kb(f["lost"]), str(f["missing_blocks"])))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(str(c).rjust(widths[i]) for i, c in enumerate(r))
        for r in rows)


def _kb(n: int) -> str:
    return f"{n // 1024} KiB"


def human(result: dict) -> str:
    lines = []
    lines.append(f"policy: {result['policy']}  replicate={result['replicate']}  "
                 f"stripe={result['stripe_bytes'] // MiB} MiB")
    lay = result["layout"]
    lines.append(f"  layout            : {lay['stripe_blocks']} extents over "
                 f"{len(lay['devices_used'])} devices "
                 f"({', '.join(lay['devices_used'])})")
    lines.append(f"  write layout      : {result['write_s']:8.3f} s")
    lines.append(f"  migration         : {result['migration_s']:8.3f} s "
                 f"({result['moved_bytes'] / MiB:.1f} MiB queued, "
                 f"{result['durable_bytes'] / MiB:.1f} MiB durable before "
                 f"{DEAD_FROM} dies at {result['failure_at_s']:.3f} s)")
    lines.append(f"  moved files       : {', '.join(result['moved_files']) or '-'}")
    bef = result["before_failure"]
    aft = result["after_failure"]
    lines.append(f"  if disk died now  : {bef['readable_pct']:5.1f}% readable, "
                 f"{len(bef['lost_files'])} files lost, "
                 f"{len(bef['partial_files'])} partial")
    lines.append(f"  after rescue (audit): {aft['readable_pct']:5.1f}% readable, "
                 f"{len(aft['lost_files'])} files lost, "
                 f"{len(aft['partial_files'])} partial")
    if aft["lost_files"]:
        lines.append(f"    lost files      : {', '.join(aft['lost_files'])}")
    if aft["partial_files"]:
        lines.append(f"    partial files   : {', '.join(aft['partial_files'])}")
    if result["layout_problems"]:
        lines.append(f"    LAYOUT PROBLEMS : {result['layout_problems']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="emit JSON")
    ap.add_argument("--replicate", type=int, default=1,
                    help="copies per file (default 1, the realistic three-disk "
                         "baseline; 2 shows what replication alone buys)")
    ap.add_argument("--detail", action="store_true",
                    help="print per-file readable/lost bytes after the failure")
    ap.add_argument("--failure-at", type=float, default=1.0,
                    help="fraction of the migration window that elapses "
                         "before the source disk dies (default 1.0 = only "
                         "interrupted at the very end)")
    args = ap.parse_args(argv)

    scenario = build_scenario(args.replicate)
    scenario.validate()
    fixtures = fixtures_for(scenario)
    results = [run(p, scenario, fixtures, replicate=args.replicate,
                   failure_at=args.failure_at)
               for p in ("direct", "striped")]
    if args.json:
        print(json.dumps({"scenario": scenario.name, "results": results},
                         indent=2, sort_keys=True))
    else:
        print(f"scenario {scenario.name}: {len(scenario.files)} fixtures, "
              f"{sum(f.size for f in scenario.files) / MiB:.0f} MiB, "
              f"{sum(d.capacity for d in scenario.devices) / MiB:.0f} MiB raw")
        for r in results:
            print()
            print(human(r))
            if args.detail:
                print()
                print(file_table(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
