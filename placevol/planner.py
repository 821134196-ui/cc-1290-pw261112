"""Two placement policies over the same fixtures and devices.

`direct`  - every file lives on one device (replicated on distinct devices when
            `scenario.replicate > 1`).  Small files bump-allocate next to each
            other on the least-loaded disk; large files are never split.

`striped` - files larger than one stripe are cut into fixed-size blocks that
            rotate across the devices, sharing a pool of narrow data lanes.
            Small files still land whole but share the same allocation pool.

Both planners are pure and deterministic: the same scenario always yields the
same layout, which is what the comparison harness relies on.
"""

from dataclasses import dataclass, field

from .config import FileSpec, Scenario


@dataclass
class Extent:
    """A contiguous run of bytes of one file copy on one device."""

    file: str
    copy: int
    block: int          # -1 == whole file (direct placement)
    device: str
    offset: int
    length: int
    lane: int = 0


@dataclass
class Placement:
    spec: FileSpec
    extents: list = field(default_factory=list)
    split: bool = False

    def device_bytes(self) -> dict:
        out = {}
        for e in self.extents:
            out[e.device] = out.get(e.device, 0) + e.length
        return out


@dataclass
class Plan:
    scenario: Scenario
    policy: str
    placements: dict = field(default_factory=dict)   # name -> Placement
    used: dict = field(default_factory=dict)         # device -> allocated bytes
    limits: dict = field(default_factory=dict)       # device -> soft byte cap
    cursor: dict = field(default_factory=dict)       # device -> bump offset
    notes: list = field(default_factory=list)

    def free_bytes(self, device: str) -> int:
        return self.limits[device] - self.used[device]

    def load_fraction(self, device: str) -> float:
        cap = self.limits[device]
        return self.used[device] / cap if cap else 0.0

    def total_used(self) -> int:
        return sum(self.used.values())

    def extents(self):
        for name in self.placements:
            yield from self.placements[name].extents


class _NoRoom(Exception):
    def __init__(self, device, need):
        super().__init__(f"no room for {need} bytes on {device}")
        self.device = device
        self.need = need


class _Allocator:
    def __init__(self, scenario: Scenario, plan: Plan):
        self.scenario = scenario
        self.plan = plan

    def alloc(self, device: str, length: int) -> int:
        d = self.scenario.device(device)
        need = _align(length, d.block_bytes)
        if self.plan.used[device] + need > self.plan.limits[device]:
            raise _NoRoom(device, need)
        off = self.plan.cursor[device]
        self.plan.used[device] += need
        self.plan.cursor[device] = off + need
        return off

    def fits(self, device: str, length: int) -> bool:
        d = self.scenario.device(device)
        need = _align(length, d.block_bytes)
        return self.plan.used[device] + need <= self.plan.limits[device]


def _align(value: int, block: int) -> int:
    return ((value + block - 1) // block) * block


def _new_plan(scenario: Scenario, policy: str, load_fraction: float) -> Plan:
    """Soft byte cap per device.

    `direct` uses the full capacity because replicas cannot spill into an
    over-target-load device, while `striped` keeps the soft target so blocks
    stay spread; its limits are raised on demand when a block would otherwise
    not fit anywhere.
    """
    plan = Plan(scenario=scenario, policy=policy)
    plan.limits = {d.name: int(d.capacity * load_fraction) for d in scenario.devices}
    plan.used = {d.name: 0 for d in scenario.devices}
    plan.cursor = {d.name: 0 for d in scenario.devices}
    return plan


def _sort_files(scenario: Scenario):
    """Largest first so bumps stay large; name breaks ties deterministically."""
    return sorted(scenario.files, key=lambda f: (f.size, f.name), reverse=True)


def direct_candidates(plan: Plan, exclude=(), extra=None, include_degraded=True):
    """Least-loaded first, healthy before sick, then faster writers, then name.

    Least-loaded keeps the direct policy spread by capacity instead of dumping
    every file on the fastest disk, which is what a real allocator does.
    """
    devices = [d for d in plan.scenario.devices if d.name not in exclude]
    if not include_degraded:
        healthy = [d for d in devices if d.healthy]
        devices = healthy or devices
    extra = extra or {}
    return sorted(
        devices,
        key=lambda d: (
            (plan.used[d.name] + extra.get(d.name, 0)) / plan.limits[d.name],
            not d.healthy,
            -d.write_bps * d.health,
            d.name,
        ),
    )


def _striped_candidates(plan: Plan, exclude=()):
    """Healthy devices ordered by how long their queue would take to drain.

    `used / effective_write_bps` estimates fill time, so a disk twice as fast
    receives roughly twice the bytes before it looks loaded.  Sick devices are
    excluded from this list and only used as an overflow pool.
    """
    devices = [d for d in plan.scenario.devices
               if d.name not in exclude and d.healthy]
    if not devices:
        devices = [d for d in plan.scenario.devices if d.name not in exclude]
    # Devices that cannot hold the soft target at least once are useless as
    # stripe hosts; this keeps a tiny leftover partition out of the rotation.
    devices = [d for d in devices if plan.limits[d.name] > 0]
    if not devices:
        raise RuntimeError("no device can hold any striped block")
    return sorted(
        devices,
        key=lambda d: (
            plan.used[d.name] / max(d.write_bps * d.health, 1),
            d.name,
        ),
    )


def _pick_from_cycle(alloc: _Allocator, plan: Plan, length, exclude):
    # Healthy devices first, then (only if nothing else fits) the degraded
    # ones.  Degraded disks stay out of the stripe pool while there is room
    # elsewhere, but they are not wasted when the workload is tight.
    healthy = _striped_candidates(plan, exclude=exclude)
    spare = [d for d in plan.scenario.devices
             if d.name not in exclude and d not in healthy]
    for d in healthy:
        if alloc.fits(d.name, length):
            return d.name
    for d in spare:
        if alloc.fits(d.name, length):
            return d.name
    # Under the soft target nothing fits; use spare physical capacity before
    # declaring failure.  This only happens near the tail of a tightly packed
    # scenario.
    need = None
    for d in healthy + spare:
        need = _align(length, d.block_bytes)
        if plan.used[d.name] + need <= d.capacity:
            plan.limits[d.name] = d.capacity
            return d.name
    raise RuntimeError("striped placement ran out of room")


def plan_direct(scenario: Scenario, load_fraction=None) -> Plan:
    """Whole-file placement; each copy is one extent on a single device."""
    if load_fraction is None:
        load_fraction = 1.0
    scenario.validate()
    plan = _new_plan(scenario, "direct", load_fraction)
    alloc = _Allocator(scenario, plan)

    for spec in _sort_files(scenario):
        chosen = []
        tentative = {}
        for d in direct_candidates(plan, exclude=chosen, extra=tentative):
            need = _align(spec.size, d.block_bytes)
            if plan.used[d.name] + tentative.get(d.name, 0) + need <= plan.limits[d.name]:
                tentative[d.name] = tentative.get(d.name, 0) + need
                chosen.append(d.name)
            if len(chosen) == scenario.replicate:
                break
        if len(chosen) < scenario.replicate:
            raise RuntimeError(
                f"cannot place {spec.name} ({spec.size} B): need "
                f"{scenario.replicate} device(s) with room")
        placement = Placement(spec=spec, split=False)
        for copy, name in enumerate(chosen):
            off = alloc.alloc(name, spec.size)
            placement.extents.append(Extent(
                file=spec.name, copy=copy, block=-1, device=name,
                offset=off, length=spec.size, lane=0))
        plan.placements[spec.name] = placement
    return plan


def plan_striped(scenario: Scenario, load_fraction=None) -> Plan:
    """Cut files into stripe-sized blocks spread over the weighted cycle."""
    if load_fraction is None:
        load_fraction = scenario.target_load
    scenario.validate()
    plan = _new_plan(scenario, "striped", load_fraction)
    alloc = _Allocator(scenario, plan)
    lane_seq = {d.name: 0 for d in scenario.devices}
    # A block needs `replicate` devices with the same amount of room, so cap
    # the stripe at the smallest soft target; otherwise a large file can never
    # place its replicas.
    stripe = min(
        scenario.stripe_bytes,
        min(plan.limits[d.name] for d in scenario.devices) // scenario.replicate,
    )
    for spec in _sort_files(scenario):
        blocks = _cut(spec.size, stripe)
        placement = Placement(spec=spec, split=len(blocks) > 1)
        for block_id, block_off, length in blocks:
            # Replicas of one block must land on different devices, but each
            # block is free to move on to the next device in the cycle.
            used_devices = set()
            for copy in range(scenario.replicate):
                name = _pick_from_cycle(alloc, plan, length, used_devices)
                used_devices.add(name)
                lane = lane_seq[name] % scenario.max_lanes_per_device
                lane_seq[name] += 1
                off = alloc.alloc(name, length)
                placement.extents.append(Extent(
                    file=spec.name, copy=copy, block=block_off, device=name,
                    offset=off, length=length, lane=lane))
        plan.placements[spec.name] = placement
    return plan


def _cut(size: int, stripe: int):
    """Return (index, file_offset, length) for each stripe block."""
    out = []
    idx = off = 0
    while off < size:
        length = min(stripe, size - off)
        out.append((idx, off, length))
        idx += 1
        off += length
    return out


def plan(scenario: Scenario, policy: str = "direct", load_fraction=None) -> Plan:
    if policy == "direct":
        return plan_direct(scenario, load_fraction)
    if policy == "striped":
        return plan_striped(scenario, load_fraction)
    raise ValueError(f"unknown policy {policy!r}")
