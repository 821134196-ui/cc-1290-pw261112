# placevol — file placement and recovery prototype

A small, pure-Python model of placing binary files across three heterogeneous
simulated disks, migrating the files that matter when one disk starts to fail,
and auditing what is still readable once that source disk is gone.

No real file I/O, no privileged disk operations: the fixtures live in memory,
and every byte that crosses a device interface is accounted for so that
migration traffic and ordinary writes visibly compete for the same bandwidth.

## Run it

```bash
python3 -m placevol.compare            # both policies, human-readable
python3 -m placevol.compare --detail   # plus per-file readable/lost bytes
python3 -m placevol.compare --json     # machine-readable
python3 -m placevol.compare --replicate 2
python3 -m placevol.compare --failure-at 0.5   # die mid-migration
python3 -m unittest discover -s tests -t .      # test suite
```

## The scenario

Three devices, each with its own read/write throughput and health:

| device | capacity | read | write | role |
|---|---|---|---|---|
| `fast-1` | 1 GiB | 900 MiB/s | 900 MiB/s | widest lane pool |
| `mid-1`  | 1 GiB | 500 MiB/s | 500 MiB/s | |
| `slow-1` | 512 MiB | 200 MiB/s | 180 MiB/s | degrades to 0.6 health, then dies |

Four fixture batches: eight tiny control files, four mid-size artefacts, and
two large bulk assets (one of them priority). Fixtures are deterministic
SHA-256-derived byte streams, so a mixed-up placement is visible in the
checksums rather than hidden by repeated patterns.

## Two layouts

**`direct`** — every file is one extent on one disk (each replica on a distinct
disk). Small files bump-allocate next to each other; large files are never
split. Largest files are placed first so the layout stays compact.

**`striped`** — files are cut into stripe-sized blocks that rotate across the
healthy galaxy of disks, each block landing on a device chosen by "least queued
time per effective write throughput". Each block may use one of
`max_lanes_per_device` narrow lanes, and the lane pool's aggregate throughput
is `min(interface, lanes × lane_bps)`.

## Migration under shared bandwidth

When `slow-1` drops to health 0.6, `plan_rescue` builds the minimum set of
moves that leaves every file with one complete copy on healthy disks:

- a file with an intact copy elsewhere costs nothing;
- a direct file stranded on the sick disk moves whole;
- a striped file moves only the blocks that sit on the sick disk, and each
  rescued file pins its blocks to one destination so it does not scatter.

`run_migrations` then times those moves on per-device FIFO read and write
channels. Foreground writes queued on a destination drain ahead of migrations,
and migrations take only their reserved share of each channel, so the rescue
pays for the bandwidth it competes with. Priority files are scheduled first.

The disk is assumed to die at `--failure-at` of the migration window (default
`1.0`, i.e. at the end); only moves whose destination write finished are
durable. At `0.5`, in-flight moves are lost and the audit shows it.

## Audit

`after_failure` walks every fixture's logical blocks, marks a byte readable
when some surviving replica exists, and reports per file:

- readable and lost bytes, missing block count;
- lost files (nothing readable) and partial files (some but not all blocks);
- the aggregate readable percentage of the workload.

`verify_layout` separately reassembles every promised copy and checks it
byte-for-byte against the fixture, so a planner int that silently truncated a
file fails loudly.

## Baseline result (replicate = 1)

| | direct | striped |
|---|---|---|
| layout extents | 14 | 63 |
| layout write | 0.456 s | 0.840 s |
| rescue queued | 82.0 MiB (3 files, whole) | 48.2 MiB (8 files, partial blocks) |
| rescue time | 1.407 s | 0.857 s |
| if `slow-1` died now | 80.7 % readable, 3 lost | 88.6 % readable, 5 lost + 3 partial |
| after rescue | 100 % readable, 0 lost | 100 % readable, 0 lost |

Both layouts recover fully when migration completes. Striped placement moves
less data and survives a mid-migration failure better in raw byte terms
(88.6 % vs 80.7 % readable), but it loses more *files* outright; direct
placement loses fewer files but each lost file is larger. With
`--failure-at 0.5` the difference is sharper: direct loses its three files
entirely, striped keeps the large files partially readable.

At `--replicate 2` every file already has a healthy second copy, so the rescue
moves nothing (striped may still move a few blocks to restore full
redundancy) and the audit is 100 % before and after.

## Layout of the code

```
placevol/
  config.py      Scenario, DeviceSpec, FileSpec, validation, health updates
  planner.py     direct / striped planners, deterministic allocation
  executor.py    per-device read/write channels, migration scheduling
  reconcile.py   rescue planning (what to move), post-move view
  audit.py       materialise fixtures, verify layouts, failure audit
  compare.py     the three-disk workload and comparison harness
tests/
  test_placevol.py
```
