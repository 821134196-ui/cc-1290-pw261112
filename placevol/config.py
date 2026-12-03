"""Input description for a placement scenario.

All sizes are expressed in bytes and all rates in bytes per second, so the
simulator never has to worry about which unit a knob is in.
"""

from dataclasses import dataclass, replace
from typing import Optional

MiB = 1024 * 1024


@dataclass(frozen=True)
class DeviceSpec:
    """One simulated disk.

    read_bps / write_bps are sustainable interface rates.  health is a
    multiplier in (0, 1] that degrades those rates once the device is sick;
    a healthy device has health == 1.0.  block_bytes is the stripe granularity.
    """

    name: str
    capacity: int
    read_bps: int
    write_bps: int
    block_bytes: int = 64 * 1024
    health: float = 1.0

    @property
    def healthy(self) -> bool:
        return self.health >= 1.0


@dataclass(frozen=True)
class FileSpec:
    """A fixture file.

    `priority` says how much this file must survive: priority files are the
    ones the migration pass protects when a device degrades.  `group` is
    informational (which fixture batch it came from).
    """

    name: str
    size: int
    priority: bool = False
    group: str = "misc"


@dataclass
class Scenario:
    devices: list
    files: list
    stripe_bytes: int = 4 * MiB
    replicate: int = 1
    lane_bps: int = 8 * MiB      # per lane on a striped pool
    max_lanes_per_device: int = 8
    migrate_slack: float = 0.25  # fraction of capacity that migration may reserve
    target_load: float = 0.85    # soft cap used by the greedy planner
    name: str = "scenario"

    def with_health(self, updates: dict) -> "Scenario":
        """Return a scenario with some devices degraded (health < 1)."""
        devices = [replace(d, health=updates.get(d.name, d.health))
                   for d in self.devices]
        return replace(self, devices=devices)

    def device(self, name: str) -> Optional[DeviceSpec]:
        for d in self.devices:
            if d.name == name:
                return d
        return None

    def validate(self) -> None:
        names = [d.name for d in self.devices]
        if len(names) != len(set(names)):
            raise ValueError("device names must be unique")
        if not self.devices:
            raise ValueError("scenario needs at least one device")
        for d in self.devices:
            if d.block_bytes <= 0:
                raise ValueError(f"{d.name}: block_bytes must be positive")
            if d.capacity <= 0:
                raise ValueError(f"{d.name}: capacity must be positive")
            if not (0.0 < d.health <= 1.0):
                raise ValueError(f"{d.name}: health must be in (0, 1]")
        for f in self.files:
            if f.size <= 0:
                raise ValueError(f"{f.name}: size must be positive")
        if self.stripe_bytes <= 0:
            raise ValueError("stripe_bytes must be positive")
        if self.replicate < 1:
            raise ValueError("replicate must be >= 1")
        total = sum(d.capacity for d in self.devices)
        need = sum(f.size for f in self.files) * self.replicate
        if need > total:
            raise ValueError(
                f"fixtures need {need} bytes but devices hold {total}")
