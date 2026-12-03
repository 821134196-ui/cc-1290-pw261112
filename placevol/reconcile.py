"""Choose what to move when a device degrades.

The reconciler prefers to keep one *complete* copy of every file on healthy
devices.  For a direct layout, a stranded file means moving the whole copy;
for a striped layout, only the blocks that actually sit on the sick device
need to move.  Blocks that already have a healthy replica elsewhere cost
nothing: they are already safe.

Moves reserve space on their destination, so two files cannot be told to
migrate onto the same last free block.  If there is not enough healthy space
for every endangered file the rescue reports them as blocked instead of over-
committing the destination.
"""

from dataclasses import dataclass, field

from .config import Scenario
from .executor import Move
from .planner import Plan


@dataclass
class Rescue:
    moves: list = field(default_factory=list)
    redundant: list = field(default_factory=list)   # healthy copy already exists
    endangered: list = field(default_factory=list)  # needs at least one move
    blocked: list = field(default_factory=list)     # no destination space
    bytes_to_move: int = 0

    def __bool__(self):
        return bool(self.moves)

    def priority_bytes(self) -> int:
        return sum(m.length for m in self.moves if m.priority)


def degraded(scenario: Scenario, cutoff: float = 0.75) -> list:
    """Devices whose health has fallen below normal operation."""
    return [d.name for d in scenario.devices if d.health < cutoff]


def _align(value: int, block: int) -> int:
    return ((value + block - 1) // block) * block


def _healthy_receivers(scenario: Scenario, bad: set, plan: Plan,
                       reserved: dict) -> dict:
    """Free byte budget per healthy device, honouring `reserved` placements."""
    out = {}
    for d in scenario.devices:
        if d.name in bad or not d.healthy:
            continue
        cap = int(d.capacity * scenario.target_load)
        out[d.name] = max(0, cap - plan.used[d.name] - reserved.get(d.name, 0))
    return out


def _pick_receiver(receivers: dict, devices: dict, length: int, *,
                   prefer=None):
    """Fastest writer with room wins; name breaks ties deterministically.

    `prefer` (a device name) is honoured when it has room, which keeps a
    rescue from scattering one file's blocks across every healthy disk.
    """
    ready = [name for name, room in receivers.items()
             if room >= _align(length, devices[name].block_bytes)]
    if not ready:
        return None
    if prefer in ready:
        return prefer
    ready.sort(key=lambda n: (-devices[n].write_bps * devices[n].health, n))
    return ready[0]


def plan_rescue(plan: Plan, bad_devices: list) -> Rescue:
    """Plan moves that give every endangered file one healthy full copy.

    The copy to rescue is the one with the fewest bytes stranded on bad
    devices, so the migration moves as little data as possible.  Within that
    copy, only extents on bad devices move (extents already on healthy devices
    stay and become part of the rescued copy).
    """
    scenario = plan.scenario
    bad = set(bad_devices)
    devices = {d.name: d for d in scenario.devices}
    rescue = Rescue()
    reserved = {}

    for name in sorted(plan.placements):
        placement = plan.placements[name]
        copies = {}
        for e in placement.extents:
            copies.setdefault(e.copy, []).append(e)

        def stranded_bytes(exts):
            return sum(e.length for e in exts if e.device in bad)

        def safe(exts):
            return all(e.device not in bad for e in exts)

        safe_copies = [c for c, exts in copies.items() if safe(exts)]
        if safe_copies:
            # Safe but under-replicated: losing one disk of redundancy is
            # worth knowing about even though nothing must move today.  With
            # replicate == 1 every surviving file is trivially "redundant",
            # so only report the degraded-redundancy case.
            if len(safe_copies) < scenario.replicate:
                rescue.redundant.append(name)
            continue

        # No complete copy survives.  Pick the copy with least data on bad
        # devices; ties settle on the lowest copy id.
        target_copy = min(copies, key=lambda c: (stranded_bytes(copies[c]), c))
        extents = sorted(
            (e for e in copies[target_copy] if e.device in bad),
            key=lambda e: (-e.length, e.block, e.device))
        rescue.endangered.append(name)
        file_moves = []
        pin = None
        for e in extents:
            dst = _pick_receiver(
                _healthy_receivers(scenario, bad, plan, reserved), devices,
                e.length, prefer=pin)
            if dst is None:
                rescue.blocked.append(name)
                file_moves = []
                break
            reserved[dst] = reserved.get(dst, 0) + _align(
                e.length, devices[dst].block_bytes)
            pin = pin or dst
            move = Move(file=name, block=e.block, src=e.device, dst=dst,
                        length=e.length, priority=placement.spec.priority)
            file_moves.append(move)
        rescue.moves.extend(file_moves)
        rescue.bytes_to_move += sum(m.length for m in file_moves)

    # Keep priority moves at the front for readability of the rescue report;
    # the executor re-sorts anyway so this is not strictly required.
    rescue.moves.sort(key=lambda m: (not m.priority, m.file, m.block))
    return rescue


def rewrite_plan(plan: Plan, rescue: Rescue, bad_devices: list) -> Plan:
    """A reporting-only view of the layout after migrations complete.

    Moved blocks leave their sick device and gain a copy on the destination.
    Unmoved extents stay put; extents still on failed devices are dropped from
    the surviving view.  Copy ids are preserved for the blocks that stayed.
    """
    from .planner import Extent, Placement

    scenario = plan.scenario
    devices = {d.name: d for d in scenario.devices}
    new = Plan(scenario=scenario, policy=plan.policy,
               used=dict(plan.used), limits=dict(plan.limits),
               cursor=dict(plan.cursor), notes=list(plan.notes))
    moved = {(m.file, m.block): m for m in rescue.moves}

    for name, placement in plan.placements.items():
        kept = []
        for e in placement.extents:
            m = moved.get((e.file, e.block))
            if m is not None and e.device == m.src:
                continue          # this copy of the block was moved away
            if m is not None and e.device == m.dst and e.copy == -1:
                continue          # the synthesised destination copy is below
            kept.append(e)
        for (file, block), m in moved.items():
            if file != name:
                continue
            base = next(e for e in placement.extents
                        if e.file == file and e.block == block)
            kept.append(Extent(
                file=file, copy=0, block=block, device=m.dst,
                offset=new.cursor[m.dst], length=base.length, lane=base.lane))
            new.used[m.dst] = new.used.get(m.dst, 0) + _align(
                m.length, devices[m.dst].block_bytes)
            new.cursor[m.dst] += _align(m.length,
                                        devices[m.dst].block_bytes)
        p = Placement(spec=placement.spec, split=placement.split)
        p.extents = [e for e in kept if e.device not in bad_devices]
        new.placements[name] = p
    return new
