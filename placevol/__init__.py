"""placevol - placement of small and large files over heterogeneous devices.

Three simulated disks with differing throughput and health.  Files are either
placed whole on a single disk (replicas on distinct disks) or split into
stripe-sized blocks that rotate across the healthy pool of data lanes.  Every
byte that crosses a device interface is accounted, so migrations and ordinary
traffic compete for the same measured bandwidth.

Typical use::

    import placevol
    from placevol.compare import build_scenario, fixtures_for, run

    sc = build_scenario(replicate=1)
    fixtures = fixtures_for(sc)
    print(run("direct", sc, fixtures, replicate=1))

Run ``python3 -m placevol.compare`` for the three-disk comparison.
"""

from .config import DeviceSpec, FileSpec, Scenario, MiB
from .planner import plan, plan_direct, plan_striped
from .executor import (completed_by, effective_write_rate, run_migrations,
                       write_layout)
from .reconcile import degraded, plan_rescue, rewrite_plan
from .audit import (after_failure, apply_moves, materialise, reconstruct,
                    verify_layout)

__all__ = [
    "DeviceSpec", "FileSpec", "Scenario", "MiB",
    "plan", "plan_direct", "plan_striped",
    "write_layout", "run_migrations", "completed_by",
    "effective_write_rate",
    "degraded", "plan_rescue", "rewrite_plan",
    "materialise", "apply_moves", "verify_layout", "after_failure",
    "reconstruct",
]
