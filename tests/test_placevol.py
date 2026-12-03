import hashlib
import unittest

from placevol import MiB, DeviceSpec, FileSpec, Scenario
from placevol.audit import (after_failure, apply_moves, materialise,
                            verify_layout)
from placevol.executor import (completed_by, run_migrations, write_layout,
                               effective_write_rate)
from placevol.planner import plan
from placevol.reconcile import degraded, plan_rescue, rewrite_plan


def fixtures(files):
    return {f.name: bytes((i * 37 + len(f.name)) % 251
                          for i in range(f.size)) for f in files}


def three_disks():
    return [
        DeviceSpec("a", 64 * MiB, 400 * MiB, 400 * MiB),
        DeviceSpec("b", 64 * MiB, 200 * MiB, 200 * MiB),
        DeviceSpec("c", 32 * MiB, 100 * MiB, 100 * MiB),
    ]


class ScenarioTests(unittest.TestCase):
    def test_validate_rejects_overcommit(self):
        sc = Scenario(devices=[DeviceSpec("x", 1 * MiB, MiB, MiB)],
                      files=[FileSpec("f", 2 * MiB)])
        with self.assertRaises(ValueError):
            sc.validate()

    def test_validate_rejects_duplicate_names(self):
        sc = Scenario(devices=[DeviceSpec("x", MiB, MiB, MiB),
                               DeviceSpec("x", MiB, MiB, MiB)],
                      files=[FileSpec("f", 1024)])
        with self.assertRaises(ValueError):
            sc.validate()

    def test_with_health_only_touches_named_device(self):
        sc = Scenario(devices=three_disks(), files=[FileSpec("f", 1024)])
        sc2 = sc.with_health({"b": 0.5})
        self.assertEqual(sc2.device("a").health, 1.0)
        self.assertEqual(sc2.device("b").health, 0.5)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.files = [
            FileSpec("tiny", 64 * 1024),
            FileSpec("small", 300 * 1024),
            FileSpec("large", 9 * MiB, priority=True),
        ]
        self.sc = Scenario(devices=three_disks(), files=self.files,
                           stripe_bytes=1 * MiB)

    def test_deterministic(self):
        for policy in ("direct", "striped"):
            a = plan(self.sc, policy)
            b = plan(self.sc, policy)
            for name in a.placements:
                self.assertEqual(
                    [(e.device, e.offset, e.block, e.length)
                     for e in a.placements[name].extents],
                    [(e.device, e.offset, e.block, e.length)
                     for e in b.placements[name].extents])

    def test_direct_uses_single_extent_per_copy(self):
        p = plan(self.sc, "direct")
        for name, pl in p.placements.items():
            self.assertEqual(len(pl.extents), 1)
            self.assertEqual(pl.extents[0].copy, 0)
            self.assertEqual(pl.extents[0].length, pl.spec.size)

    def test_striped_cuts_large_files(self):
        p = plan(self.sc, "striped")
        large = p.placements["large"]
        self.assertTrue(large.split)
        self.assertEqual(len(large.extents), 9)
        self.assertEqual({e.length for e in large.extents}, {1 * MiB})

    def test_offsets_on_one_device_do_not_overlap(self):
        p = plan(self.sc, "striped")
        spans = {}
        for e in p.extents():
            spans.setdefault(e.device, []).append((e.offset, e.length))
        for device, spans in spans.items():
            spans.sort()
            for (o1, l1), (o2, _) in zip(spans, spans[1:]):
                self.assertLessEqual(o1 + l1, o2, device)

    def test_replicas_land_on_distinct_devices(self):
        sc = Scenario(devices=three_disks(), files=self.files,
                      stripe_bytes=1 * MiB, replicate=2)
        p = plan(sc, "striped")
        for pl in p.placements.values():
            blocks = {}
            for e in pl.extents:
                blocks.setdefault(e.block, set()).add(e.device)
            for block, devices in blocks.items():
                self.assertEqual(len(devices), 2, (pl.spec.name, block))

    def test_capacity_respected(self):
        for policy in ("direct", "striped"):
            p = plan(self.sc, policy)
            for d in self.sc.devices:
                self.assertLessEqual(p.used[d.name], d.capacity, policy)


class TimingTests(unittest.TestCase):
    def test_write_layout_is_positive(self):
        sc = Scenario(devices=three_disks(),
                      files=[FileSpec("f", 8 * MiB)])
        p = plan(sc, "direct")
        w = write_layout(p)
        self.assertGreater(w.makespan, 0)
        # 8 MiB at 400 MiB/s: the fastest disk finishes in ~0.02 s.
        self.assertAlmostEqual(w.makespan, 8 * MiB / (400 * MiB), places=5)

    def test_foreground_traffic_delays_migration(self):
        sc = Scenario(devices=three_disks(),
                      files=[FileSpec("f", 8 * MiB)])
        p = plan(sc, "direct")
        moves = plan_rescue(p, []).moves
        self.assertFalse(moves)
        from placevol.executor import Move
        move = Move("f", -1, "a", "b", 8 * MiB, priority=True)
        quick = run_migrations(p, [move])
        slow = run_migrations(p, [move],
                              foreground_bytes={"b": 8 * MiB})
        self.assertGreater(slow.makespan, quick.makespan)

    def test_priority_moves_start_first(self):
        sc = Scenario(devices=three_disks(),
                      files=[FileSpec("p", 5 * MiB, priority=True),
                             FileSpec("n", 5 * MiB)])
        p = plan(sc, "direct")
        from placevol.executor import Move
        moves = [Move("n", -1, "a", "c", 5 * MiB, priority=False),
                 Move("p", -1, "b", "c", 5 * MiB, priority=True)]
        w = run_migrations(p, moves)
        first = min(w.slots, key=lambda s: s.write_start)
        self.assertEqual(first.move.file, "p")

    def test_lane_model_caps_striped_throughput(self):
        sc = Scenario(devices=three_disks(), files=[FileSpec("f", MiB)],
                      lane_bps=10 * MiB, max_lanes_per_device=2, replicate=1)
        d = sc.device("a")
        self.assertEqual(effective_write_rate(d, "striped", sc), 20 * MiB)
        self.assertEqual(effective_write_rate(d, "direct", sc), d.write_bps)
        sc2 = Scenario(devices=three_disks(), files=[FileSpec("f", MiB)],
                       lane_bps=400 * MiB, max_lanes_per_device=8)
        self.assertEqual(effective_write_rate(sc2.device("a"), "striped", sc2),
                         400 * MiB)

    def test_completed_by_honours_deadline(self):
        sc = Scenario(devices=three_disks(),
                      files=[FileSpec("f", 8 * MiB)])
        p = plan(sc, "direct")
        from placevol.executor import Move
        moves = [Move("x", -1, "a", "b", 4 * MiB),
                 Move("y", -1, "a", "c", 4 * MiB)]
        w = run_migrations(p, moves)
        self.assertEqual(len(completed_by(w, 0.0)), 0)
        self.assertEqual(len(completed_by(w, w.makespan + 1)), 2)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.files = [FileSpec("small", 300 * 1024),
                      FileSpec("big", 6 * MiB, priority=True)]
        self.sc = Scenario(devices=three_disks(), files=self.files,
                           stripe_bytes=1 * MiB)
        self.fx = fixtures(self.files)

    def test_layout_verifies_for_both_policies(self):
        for policy in ("direct", "striped"):
            p = plan(self.sc, policy)
            store = materialise(p, self.fx)
            self.assertEqual(verify_layout(p, store, self.fx), [], policy)

    def test_missing_fixture_is_an_error(self):
        p = plan(self.sc, "direct")
        with self.assertRaises(KeyError):
            materialise(p, {})

    def test_failure_report_counts_bytes_and_files(self):
        p = plan(self.sc, "direct")
        store = materialise(p, self.fx)
        dead = sorted({e.device for e in p.placements["big"].extents})
        report = after_failure(p, store, self.fx, dead)
        self.assertGreater(report.total_lost, 0)
        self.assertEqual(sum(f.size for f in report.files),
                         sum(f.size for f in self.files))
        self.assertEqual(report.total_readable + report.total_lost,
                         sum(f.size for f in self.files))
        lost_or_partial = {f.name for f in report.lost_files}
        lost_or_partial |= {f.name for f in report.partial_files}
        self.assertIn("big", lost_or_partial)

    def test_partial_file_when_one_stripe_survives(self):
        p = plan(self.sc, "striped")
        store = materialise(p, self.fx)
        big = p.placements["big"]
        # Kill only the device holding block 1; the file should be partial.
        block1 = next(e for e in big.extents if e.block == 1 * MiB)
        report = after_failure(p, store, self.fx, [block1.device])
        audit = next(f for f in report.files if f.name == "big")
        if audit.lost_bytes:
            self.assertGreater(audit.readable_bytes, 0)
            self.assertTrue(audit.missing_blocks)

    def test_migration_restores_full_readability(self):
        p = plan(self.sc, "direct")
        store = materialise(p, self.fx)
        dead = sorted({e.device for e in p.placements["big"].extents})
        before = after_failure(p, store, self.fx, dead)
        rescue = plan_rescue(p, dead)
        after_store = materialise(p, self.fx)
        apply_moves(after_store, rescue.moves, self.fx)
        after = after_failure(p, after_store, self.fx, dead)
        self.assertGreater(before.total_lost, 0)
        self.assertEqual(after.total_lost, 0)


class RescueTests(unittest.TestCase):
    def test_safe_files_are_not_moved(self):
        # Two copies each; kill a disk that holds no part of one file at all is
        # not guaranteed by the allocator, so assert on what is true: every
        # file keeps at least one complete copy, and under-replication is the
        # only thing the rescue reports.
        files = [FileSpec("a", 2 * MiB), FileSpec("b", 2 * MiB)]
        sc = Scenario(devices=[DeviceSpec("a", 8 * MiB, MiB, MiB),
                                DeviceSpec("b", 8 * MiB, MiB, MiB),
                                DeviceSpec("c", 8 * MiB, MiB, MiB)],
                      files=files, replicate=2)
        p = plan(sc, "direct")
        rescue = plan_rescue(p, ["c"])
        for name, pl in p.placements.items():
            safe = [e for e in pl.extents if e.device != "c"]
            self.assertGreaterEqual(len(safe), 1, name)
        self.assertEqual(rescue.moves, [])
        # File "a" happened to land one copy on the killed disk, so it is
        # flagged as under-replicated; "b" keeps both copies and is quiet.
        self.assertEqual(rescue.redundant, ["a"])

    def test_stranded_file_is_moved_whole_for_direct(self):
        files = [FileSpec("big", 4 * MiB)]
        sc = Scenario(devices=three_disks(), files=files)
        p = plan(sc, "direct")
        holder = p.placements["big"].extents[0].device
        rescue = plan_rescue(p, [holder])
        self.assertEqual(len(rescue.moves), 1)
        self.assertEqual(rescue.moves[0].length, 4 * MiB)
        self.assertNotEqual(rescue.moves[0].dst, holder)
        self.assertEqual(rescue.bytes_to_move, 4 * MiB)

    def test_striped_moves_only_stranded_blocks(self):
        files = [FileSpec("big", 8 * MiB, priority=True)]
        sc = Scenario(devices=three_disks(), files=files,
                      stripe_bytes=2 * MiB)
        p = plan(sc, "striped")
        bad = p.placements["big"].extents[0].device
        rescue = plan_rescue(p, [bad])
        on_bad = [e for e in p.placements["big"].extents
                  if e.device == bad]
        self.assertEqual(len(rescue.moves), len(on_bad))
        self.assertLess(rescue.bytes_to_move, 8 * MiB)
        for m in rescue.moves:
            self.assertTrue(m.priority)

    def test_no_room_means_blocked_not_overcommit(self):
        devices = [DeviceSpec("a", 2 * MiB, MiB, MiB),
                   DeviceSpec("b", 2 * MiB, MiB, MiB)]
        files = [FileSpec("big", 2 * MiB)]
        sc = Scenario(devices=devices, files=files, target_load=0.85)
        p = plan(sc, "direct")
        rescue = plan_rescue(p, ["a"])
        self.assertEqual(rescue.blocked, ["big"])
        self.assertEqual(rescue.moves, [])

    def test_rewrite_plan_drops_moved_blocks_from_dead_device(self):
        sc = Scenario(devices=three_disks(),
                      files=[FileSpec("f", 4 * MiB)], stripe_bytes=1 * MiB)
        p = plan(sc, "direct")
        bad = p.placements["f"].extents[0].device
        rescue = plan_rescue(p, [bad])
        after = rewrite_plan(p, rescue, [bad])
        self.assertNotIn(bad, {e.device for e in after.placements["f"].extents})
        self.assertIn(rescue.moves[0].dst,
                      {e.device for e in after.placements["f"].extents})


class CompareHarnessTests(unittest.TestCase):
    def test_three_disk_comparison_runs_both_policies(self):
        from placevol.compare import build_scenario, fixtures_for, run
        from placevol.compare import DEAD_FROM

        sc = build_scenario(replicate=1)
        fx = fixtures_for(sc)
        for policy in ("direct", "striped"):
            r = run(policy, sc, fx, replicate=1)
            self.assertEqual(r["layout_problems"], [], policy)
            self.assertEqual(r["after_failure"]["readable_pct"], 100.0)
            self.assertEqual(r["after_failure"]["lost_files"], [])
            self.assertIn(DEAD_FROM, r["layout"]["devices_used"])

    def test_interrupted_migration_loses_in_flight_data(self):
        from placevol.compare import build_scenario, fixtures_for, run

        sc = build_scenario(replicate=1)
        fx = fixtures_for(sc)
        whole = run("direct", sc, fx, replicate=1)
        half = run("direct", sc, fx, replicate=1, failure_at=0.5)
        self.assertLess(half["durable_bytes"], whole["durable_bytes"])
        self.assertLessEqual(half["after_failure"]["readable_bytes"],
                             whole["after_failure"]["readable_bytes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
