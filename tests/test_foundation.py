import random
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch

from pixelart.__main__ import check
from pixelart.config import load_config
from pixelart.runtime import initialize


class FoundationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()

    def test_baseline(self):
        self.assertEqual((self.config.batch_size, self.config.image_size), (8, 64))

    def test_invalid_settings(self):
        for key, value in [
            ("device", "gpu"), ("image_size", 63), ("seed", -1),
            ("batch_size", False), ("batch_size", 0), ("mixed_precision", "false"),
            ("learning_rate", float("nan")), ("learning_rate", 0),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                replace(self.config, **{key: value})

    @patch("torch.cuda.is_available", return_value=False)
    def test_cpu_fallback_and_explicit_cuda(self, _):
        self.assertEqual(initialize(replace(self.config, device="auto")).type, "cpu")
        with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
            initialize(replace(self.config, device="cuda"))

    def test_seed(self):
        def draw():
            initialize(replace(self.config, device="cpu"))
            return random.random(), np.random.rand(), torch.rand(()).item()

        self.assertEqual(draw(), draw())

    def test_cpu_update(self):
        check(replace(self.config, device="cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_update(self):
        check(replace(self.config, device="cuda"))
