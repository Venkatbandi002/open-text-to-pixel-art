import unittest

import torch

from pixelart.text import captions, guided
from pixelart.unet import UNet


class TextTests(unittest.TestCase):
    def test_caption_alignment(self):
        rows = [{"color": "blue", "family": "book", "caption": "a blue book, pixel art"}]
        self.assertEqual(captions(rows), ["a blue book", "a blue book, pixel art", ""])

    def test_guidance(self):
        values = torch.tensor([2., 5., 1.])
        context = (values, torch.ones(3, dtype=torch.bool))
        x = torch.zeros(2)
        t = torch.zeros(2, dtype=torch.long)

        def model(x, t, ctx):
            return x + ctx[0]

        for scale, expected in [(0, [1., 1.]), (1, [2., 5.]), (3, [4., 13.])]:
            torch.testing.assert_close(guided(model, context, scale)(x, t), torch.tensor(expected))

    def test_warm_start_and_padding(self):
        torch.manual_seed(2)
        prior, model = UNet(), UNet(True)
        model.load_state_dict(prior.state_dict(), strict=False)
        x, t = torch.randn(2, 3, 16, 16), torch.tensor([14, 875])
        tokens = torch.randn(2, 4, 384)
        mask = torch.tensor([[True, True, False, False]] * 2)
        output = model(x, t, (tokens, mask))
        torch.testing.assert_close(output, prior(x, t))
        output.square().mean().backward()
        for layer in (model.text_mid, model.text_up):
            self.assertGreater(layer.attention.out_proj.weight.grad.norm().item(), 0)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.startswith("text_"):
                    p.sub_(p.grad)
            reference = model(x, t, (tokens, mask))
            tokens[:, 2:] = torch.randn_like(tokens[:, 2:])
            torch.testing.assert_close(model(x, t, (tokens, mask)), reference)
            tokens[:, 1] *= -1
            self.assertFalse(torch.allclose(model(x, t, (tokens, mask)), reference))
