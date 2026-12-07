"""The whole-sequence forward used by updates matches the tick-by-tick one used to act."""

import unittest

try:
    import torch

    from training import rl
except ImportError:  # the runtime image has no torch
    torch = None


@unittest.skipUnless(torch, "torch is installed only in the training image")
class SequenceForwardTest(unittest.TestCase):
    def test_sequence_forward_equals_stepping(self) -> None:
        net = rl.make_net(3)
        x = torch.rand((21, 5, 6), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            for stepped, whole in zip(rl._forward(net, x), rl._sequence(net, x)):
                self.assertEqual(stepped.shape, whole.shape)
                self.assertLessEqual(float((stepped - whole).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
