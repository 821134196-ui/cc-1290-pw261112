"""Timing model: where write and migration bytes actually queue.

Each device has independent read and write channels sized by
`rate * health`.  A copy of `n` bytes on a device occupies its write channel
for `n / write_bps` seconds; a migration also occupies the source's read
channel and the destination's write channel.  Channels are FIFO, so migration
waits behind ordinary writes already queued on the destination and those
ordinary writes wait behind migrations still in flight.

All byte counts here are simulated.  `audit.py` is what touches real fixtures.
"""

from dataclasses import dataclass, field

from .config import Scenario
from .planner import Plan


@dataclass
class DeviceClock:
    name: str
    read_bps: float
    write_bps: float
    read_free: float = 0.0
    write_free: float = 0.0
    bytes_read: int = 0
    bytes_written: int = 0

    def read_time(self, n: int) -> float:
        return n / self.read_bps if self.read_bps > 0 else float("inf")

    def write_time(self, n: int) -> float:
        return n / self.write_bps if self.write_bps > 0 else float("inf")


@dataclass
class Move:
    file: str
    block: int
    src: str
    dst: str
    length: int
    priority: bool = False


@dataclass
class Slot:
    move: Move
    read_start: float
    read_end: float
    write_start: float
    write_end: float

    @property
    def end(self) -> float:
        return self.write_end


@dataclass
class Window:
    slots: list = field(default_factory=list)
    makespan: float = 0.0
    clocks: dict = field(default_factory=dict)

    def per_file(self) -> dict:
        out = {}
        for s in self.slots:
            out.setdefault(s.move.file, []).append(s)
        return out

    def per_device(self) -> dict:
        return {
            name: {
                "read_s": c.read_free,
                "write_s": c.write_free,
                "read_bytes": c.bytes_read,
                "write_bytes": c.bytes_written,
            }
            for name, c in self.clocks.items()
        }


def effective_write_rate(device, policy: str, scenario: Scenario) -> float:
    """Bytes/s a device can sustain for this policy.

    Direct placement uses one wide stream, so the interface rate is the cap.
    Striped placement writes through `max_lanes_per_device` narrow lanes: the
    aggregate is `lanes * lane_bps` unless that exceeds the interface, in which
    case the interface is the bottleneck.  This is what makes the lane knobs
    matter when lanes are narrow, and harmless when they are not.
    """
    if policy == "striped":
        lanes = max(1, scenario.max_lanes_per_device)
        return min(device.write_bps, lanes * scenario.lane_bps)
    return float(device.write_bps)


def clocks_for(scenario: Scenario, *, share: float = 1.0,
               only=None, policy: str = "direct") -> dict:
    """Fresh channels.  `share` is the fraction of the interface reserved."""
    out = {}
    for d in scenario.devices:
        if only is not None and d.name not in only:
            continue
        rate_r = d.read_bps * d.health * max(share, 0.0)
        rate_w = effective_write_rate(d, policy, scenario) * d.health * max(share, 0.0)
        out[d.name] = DeviceClock(d.name, rate_r, rate_w)
    return out


def write_layout(plan: Plan, *, share: float = 1.0) -> Window:
    """Time to materialise the whole layout from nothing.

    Direct copies are a single wide write.  Striped copies are split across
    lanes, but a file's blocks land on different disks, so the lanes are
    independent streams rather than a serialised queue: two blocks of the same
    file can be in flight at once.  Ordering by file keeps the model easy to
    reason about while still charging each device only for its own bytes.
    """
    clocks = clocks_for(plan.scenario, share=share, policy=plan.policy)
    window = Window(clocks=clocks)
    for extent in plan.extents():
        clock = clocks[extent.device]
        start = clock.write_free
        dur = clock.write_time(extent.length)
        clock.write_free = start + dur
        clock.bytes_written += extent.length
        window.slots.append(Slot(
            move=Move(extent.file, extent.block, "", extent.device,
                      extent.length),
            read_start=0.0, read_end=0.0,
            write_start=start, write_end=start + dur))
    window.makespan = max((c.write_free for c in clocks.values()), default=0)
    return window


def run_migrations(plan: Plan, moves, *,
                   read_share: float = 0.5,
                   write_share: float = 0.5,
                   foreground_bytes=None,
                   scenario: Scenario = None) -> Window:
    """Schedule moves on shared channels.

    `foreground_bytes` is ordinary write traffic (bytes per device) that
    arrives during the migration window and is queued *ahead* of the moves.
    Priority files go first; within a class, larger blocks go first so long
    reads begin early.  Source reads and destination writes are pipelined:
    a move starts writing as soon as its read finishes, even if the read of
    the next move has not.
    """
    base = scenario or plan.scenario
    clocks = clocks_for(base, share=1.0, policy=plan.policy)
    # Migrations run against the current (possibly degraded) health and only
    # get the reserved share of each channel.  Ordinary write traffic queued
    # below is already in *bytes*, so it is charged at the same share.
    for c in clocks.values():
        c.read_bps *= max(read_share, 0.0)
        c.write_bps *= max(write_share, 0.0)
    window = Window(clocks=clocks)

    for name, nbytes in (foreground_bytes or {}).items():
        clock = clocks.get(name)
        device = base.device(name)
        if clock is None or device is None or nbytes <= 0:
            continue
        # Foreground traffic is ordinary whole-device writes, not striped
        # through the lane pool, so it drains at the interface rate.
        raw = device.write_bps * device.health * max(write_share, 0.0)
        if raw <= 0:
            clock.write_free = float("inf")
            continue
        clock.bytes_written += nbytes
        clock.write_free += nbytes / raw

    ordered = sorted(moves, key=lambda m: (not m.priority, -m.length, m.file,
                                           m.block, m.src, m.dst))
    for move in ordered:
        src = clocks[move.src]
        dst = clocks[move.dst]
        read_start = src.read_free
        read_end = read_start + src.read_time(move.length)
        src.read_free = read_end
        src.bytes_read += move.length
        write_start = max(read_end, dst.write_free)
        write_end = write_start + dst.write_time(move.length)
        dst.write_free = write_end
        dst.bytes_written += move.length
        window.slots.append(Slot(
            move=move, read_start=read_start, read_end=read_end,
            write_start=write_start, write_end=write_end))
    window.makespan = max(
        (max(c.read_free, c.write_free) for c in clocks.values()), default=0)
    return window


def completed_by(window: Window, deadline: float) -> list:
    """Moves whose destination write finished before `deadline`.

    Migration is usually interrupted rather than allowed to run forever.  Only
    completed moves are durable; anything still in flight when the source disk
    dies is not rescued.
    """
    return [s.move for s in window.slots if s.write_end <= deadline]
