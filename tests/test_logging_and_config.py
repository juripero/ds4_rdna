"""Tests for aggregated per-rank logging, validate_vllm log markers, and config."""

from __future__ import annotations

import logging
import os
import types
import unittest
from unittest import mock

import torch

from vllm_expert_cache.backends import generic
from vllm_expert_cache.config import settings, validate_speculation


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append((record.levelno, record.getMessage()))


class TestLoggingAndConfig(unittest.TestCase):
    def test_arm_target_layers_emits_single_info_summary_with_validate_markers(self):
        logger = logging.getLogger("test.expert_cache.summary")
        logger.setLevel(logging.DEBUG)
        handler = _ListHandler()
        logger.addHandler(handler)
        logger.propagate = False

        class DummyLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._expert_cache_triton_preflight = True
                self.quant_method = object()

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l0 = DummyLayer()
                self.l1 = DummyLayer()
                self.l2 = DummyLayer()

        def fake_arm(layer, method, log, *, log_summary=True):
            layer._expert_cache = types.SimpleNamespace(
                S=64,
                E=256,
                slot_bytes=1024,
                uva_marked_count=4,
                uva_total_count=4,
                role="target",
            )
            return True

        model = DummyModel()
        with mock.patch.dict(os.environ, {"EXPERT_CACHE_DISABLE": "0"}):
            with mock.patch.object(generic, "arm", side_effect=fake_arm):
                generic.arm_target_layers(model, logger)

        info_msgs = [msg for lvl, msg in handler.records if lvl == logging.INFO]
        self.assertEqual(len(info_msgs), 1)
        summary = info_msgs[0]
        self.assertIn("armed 3 DeepSeek paged target layers", summary)
        self.assertIn("gfx1201 Triton MXFP4 adapter", summary)
        self.assertIn("total slot bytes=3072", summary)
        self.assertIn("vLLM UVA-marked routed tensors=4/4", summary)

    def test_slots_for_draft_and_target(self):
        with mock.patch.dict(os.environ, {"EXPERT_CACHE_SLOTS": "64"}):
            self.assertEqual(settings.slots_for(256, role="target"), 64)
            self.assertEqual(settings.slots_for(256, role="draft"), 256)

    def test_validate_speculation_accepts_dspark_and_rejects_unknown(self):
        good = types.SimpleNamespace(
            method="dspark",
            custom_method=None,
            draft_model_config=types.SimpleNamespace(
                hf_config=types.SimpleNamespace(architectures=["DSparkV41DraftModel"])
            ),
        )
        validate_speculation(good)
        bad = types.SimpleNamespace(method="eagle3", custom_method=None)
        with self.assertRaises(ValueError):
            validate_speculation(bad)


if __name__ == "__main__":
    unittest.main()
