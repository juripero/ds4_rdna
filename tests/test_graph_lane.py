"""Tests for ExecutionLane capture-stream adoption, wrapper guards, and fault isolation."""

from __future__ import annotations

import types
import unittest

from vllm_expert_cache.backends import triton_mxfp4_graph as gm


class _FakeOps:
    def __init__(self):
        self.is_capturing = False
        self.cur_stream = "default"
        self.joins = []

    def capturing(self):
        return self.is_capturing

    def stream(self):
        return self.cur_stream

    def join(self, prev, cur):
        self.joins.append((prev, cur))
        return ("event", prev, cur)


class _FakeCache:
    def __init__(self, sig=1):
        self.sig = sig
        self.started = False
        self.failed = False

    def graph_signature(self):
        return self.sig


class TestGraphLane(unittest.TestCase):
    def test_wrapper_capture_adopts_single_side_stream_and_fences(self):
        ops = _FakeOps()
        lane = gm.ExecutionLane(ops=ops)
        cache = _FakeCache()
        lane.register(cache, "default")

        lease = gm.GraphLease()
        with lane.execution("capture", lease):
            self.assertTrue(lane.in_capture_flow())
            # Simulate torch.cuda.graph() switching to an internal side stream.
            ops.cur_stream = "side_capture_stream"
            ops.is_capturing = True
            with lane.cache_call(cache):
                pass
            # Second call on the same side capture stream succeeds.
            with lane.cache_call(cache):
                pass
            # A second *different* auxiliary stream during capture is still rejected.
            ops.cur_stream = "rogue_aux_stream"
            with self.assertRaises(RuntimeError):
                with lane.cache_call(cache):
                    pass
            ops.is_capturing = False
            ops.cur_stream = "default"

        # Reset failed flag from the deliberate negative test above and test clean capture->replay
        cache.failed = False
        ops = _FakeOps()
        lane = gm.ExecutionLane(ops=ops)
        lane.register(cache, "default")
        lease = gm.GraphLease()
        with lane.execution("capture", lease):
            ops.cur_stream = "side_capture_stream"
            ops.is_capturing = True
            with lane.cache_call(cache):
                pass
            ops.is_capturing = False
            ops.cur_stream = "default"
        # Next eager call on default stream must fence the side capture stream.
        with lane.cache_call(cache):
            pass
        self.assertIn(("side_capture_stream", "default"), ops.joins)

    def test_standard_wrapper_warmup_only_does_not_crash_on_none_graph(self):
        ops = _FakeOps()
        lane = gm.ExecutionLane(ops=ops)
        cache = _FakeCache()
        lane.register(cache, "default")

        orig_current_lane = gm._current_lane
        gm._current_lane = lambda: lane
        try:
            class FakeWrapper:
                runtime_mode = "FULL"

                def __init__(self):
                    self.concrete_cudagraph_entries = {}
                    self.calls = 0

                def __call__(self, x):
                    self.calls += 1
                    # Call 1 is warmup-only: leaves entry.cudagraph = None.
                    if self.calls == 1:
                        self.concrete_cudagraph_entries["k"] = types.SimpleNamespace(cudagraph=None)
                        return x + 1
                    # Call 2 actually captures the graph.
                    if self.calls == 2:
                        ops.is_capturing = True
                        ops.cur_stream = "capture_s"
                        with lane.cache_call(cache):
                            pass
                        ops.is_capturing = False
                        ops.cur_stream = "default"
                        self.concrete_cudagraph_entries["k"].cudagraph = object()
                        return x + 2
                    return x + 3

                def clear_graphs(self):
                    self.concrete_cudagraph_entries.clear()

            ctx = types.SimpleNamespace(cudagraph_runtime_mode="FULL", batch_descriptor="k")
            gm.patch_standard_wrapper(FakeWrapper, lambda: True, lambda: ctx, "NONE")
            w = FakeWrapper()
            self.assertEqual(w(10), 11)  # warmup-only, no KeyError/token-of-None
            self.assertEqual(w(10), 12)  # real capture seals lease
            self.assertEqual(w(10), 13)  # replay validates lease cleanly
        finally:
            gm._current_lane = orig_current_lane

    def test_breakable_wrapper_none_capture_handled(self):
        ops = _FakeOps()
        lane = gm.ExecutionLane(ops=ops)
        cache = _FakeCache()
        lane.register(cache, "default")

        orig_current_lane = gm._current_lane
        gm._current_lane = lambda: lane
        try:
            class FakeBreakable:
                def _capture(self, entry, args, kwargs):
                    entry.capture = None
                    return "warmed"

                def _replay(self, entry, args, kwargs):
                    return "replayed"

                def clear_graphs(self):
                    pass

            gm.patch_breakable_wrapper(FakeBreakable)
            b = FakeBreakable()
            entry = types.SimpleNamespace(capture=None)
            self.assertEqual(b._capture(entry, (), {}), "warmed")
            self.assertNotIn(id(entry), gm._records(b))
        finally:
            gm._current_lane = orig_current_lane


if __name__ == "__main__":
    unittest.main()
