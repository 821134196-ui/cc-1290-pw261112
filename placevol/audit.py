"""Verify what is still readable after a device dies.

Two questions drive this module:

1. *Did every extent actually get written?*  `verify_layout` checks each
   fixture is reconstructible from the copies the plan promised.
2. *After the source disk of the migration fails, which bytes are still
   readable and which files are lost?*  `after_failure` walks the real
   fixture bytes, skipping every extent that lived on failed devices, and
   reports per-file readable prefixes/survival.
"""

import hashlib
from dataclasses import dataclass, field

from .config import Scenario
from .planner import Extent, Plan


@dataclass
class BlockCopy:
    file: str
    block: int
    copy: int
    device: str
    offset: int
    length: int
    digest: str


@dataclass
class Store:
    """In-memory mirror of the simulated devices' block contents."""

    scenario: Scenario
    blocks: list = field(default_factory=list)
    contents: dict = field(default_factory=dict)   # digest -> bytes

    def add(self, fixture: bytes, extent: Extent, file_size: int) -> None:
        start = 0 if extent.block < 0 else extent.block
        length = extent.length
        chunk = fixture[start:start + length]
        digest = hashlib.sha256(chunk).hexdigest()
        self.contents.setdefault(digest, chunk)
        self.blocks.append(BlockCopy(
            file=extent.file, block=extent.block, copy=extent.copy,
            device=extent.device, offset=extent.offset,
            length=length, digest=digest))


def materialise(plan: Plan, fixtures: dict) -> Store:
    """Write fixture bytes into the simulated slots of a plan."""
    store = Store(plan.scenario)
    for name, placement in plan.placements.items():
        data = fixtures.get(name)
        if data is None:
            raise KeyError(f"fixture for {name!r} is missing")
        if len(data) != placement.spec.size:
            raise ValueError(
                f"{name}: fixture {len(data)} B vs spec {placement.spec.size} B")
        for extent in placement.extents:
            store.add(data, extent, placement.spec.size)
    return store


def apply_moves(store: Store, moves, fixtures: dict) -> None:
    """Make planned moves real in the store (as a completed migration would)."""
    for move in moves:
        data = fixtures[move.file]
        start = 0 if move.block < 0 else move.block
        length = len(data) if move.block < 0 else move.length
        chunk = data[start:start + length]
        digest = hashlib.sha256(chunk).hexdigest()
        store.contents.setdefault(digest, chunk)
        store.blocks.append(BlockCopy(
            file=move.file, block=move.block, copy=-2, device=move.dst,
            offset=0, length=length, digest=digest))


@dataclass
class FileAudit:
    name: str
    size: int
    readable_bytes: int
    lost_bytes: int
    readable_device_blocks: dict = field(default_factory=dict)
    missing_blocks: list = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.lost_bytes == 0


@dataclass
class FailureReport:
    failed: list
    files: list = field(default_factory=list)
    total_readable: int = 0
    total_lost: int = 0

    @property
    def lost_files(self) -> list:
        """Files with no readable bytes at all."""
        return [f for f in self.files if f.readable_bytes == 0]

    @property
    def partial_files(self) -> list:
        """Files that survive but not completely."""
        return [f for f in self.files
                if 0 < f.readable_bytes < f.size]

    @property
    def intact_files(self) -> list:
        return [f for f in self.files if f.complete]


def verify_layout(plan: Plan, store: Store, fixtures: dict) -> list:
    """Reassemble every promised copy; empty list means the layout is sound.

    Each copy must contain exactly one extent per logical block, in file order,
    and the bytes must hash back to the fixture.  Blocks are matched by their
    file offset, so a split copy and a whole-file copy validate the same way.
    """
    problems = []
    for name, placement in plan.placements.items():
        data = fixtures[name]
        layout = _logical_blocks(placement)
        for copy in range(plan.scenario.replicate):
            pieces = sorted(
                (e for e in placement.extents if e.copy == copy),
                key=lambda e: e.block if e.block >= 0 else 0)
            if not pieces:
                problems.append(f"{name}: copy {copy} has no extents")
                continue
            got = ([(e.block if e.block >= 0 else -1) for e in pieces],
                   [e.length for e in pieces])
            want = (sorted(layout), [layout[b][1] for b in sorted(layout)])
            if got != want:
                problems.append(
                    f"{name}: copy {copy} blocks {got} do not match {want}")
                continue
            rebuilt = b"".join(
                store.contents[b.digest] for b in store.blocks
                if b.file == name and b.copy == copy)
            if rebuilt != data:
                problems.append(
                    f"{name}: copy {copy} rebuilds {len(rebuilt)} B "
                    f"but fixture is {len(data)} B")
    return problems


def after_failure(plan: Plan, store: Store, fixtures: dict,
                  failed_devices: list) -> FailureReport:
    """Read back what survives when `failed_devices` vanish.

    Bytes are readable when at least one surviving replica of the block exists.
    For a split file we still want the human answer: how many bytes can be
    reassembled, and which files are gone entirely.  A file with some but not
    all blocks readable counts as partial.
    """
    failed = set(failed_devices)
    report = FailureReport(failed=sorted(failed))
    for name, placement in plan.placements.items():
        spec = placement.spec
        data = fixtures[name]
        logical = _logical_blocks(placement)
        readable = 0
        missing = []
        device_blocks = {}
        for block_id, (start, length) in logical.items():
            live = [b for b in store.blocks
                    if b.file == name and b.block == block_id
                    and b.device not in failed]
            if live:
                readable += length
                device_blocks[block_id] = sorted({b.device for b in live})
            else:
                missing.append(block_id)
        report.files.append(FileAudit(
            name=name, size=len(data), readable_bytes=readable,
            lost_bytes=len(data) - readable,
            readable_device_blocks=device_blocks, missing_blocks=missing))
        report.total_readable += readable
        report.total_lost += len(data) - readable
    return report


def _logical_blocks(placement) -> dict:
    """block id -> (offset, length) of the file's logical content."""
    out = {}
    for e in placement.extents:
        if e.copy != 0:
            continue
        if e.block < 0:
            out[-1] = (0, e.length)
        else:
            out[e.block] = (e.block, e.length)
    return out


def reconstruct(placement, store: Store, fixtures: dict,
                failed_devices: list) -> bytes:
    """Best-effort concatenation of surviving blocks, in file order."""
    failed = set(failed_devices)
    data = fixtures[placement.spec.name]
    out = []
    for block_id, (start, length) in sorted(_logical_blocks(placement).items()):
        live = [b for b in store.blocks
                if b.file == placement.spec.name and b.block == block_id
                and b.device not in failed]
        out.append(store.contents[live[0].digest] if live else b"\x00" * length)
    return b"".join(out)
