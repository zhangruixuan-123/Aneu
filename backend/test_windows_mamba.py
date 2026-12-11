
import unittest

import torch

from windows_mamba import scan


class ScanTest(unittest.TestCase):
    def subsystems(self, device):
        rng = torch.Generator().manual_seed(12)
        for length, chunk in ((1, 7), (19, 7), (519, 256)):
            def random(*shape):
                return torch.randn(shape, generator=rng).to(device)
            u = random(2, 5, length)
            delta = torch.nn.functional.softplus(random(2, 5, length))
            a = -random(5, 4).exp()
            b, c = random(2, 4, length), random(2, 4, length)
            history = []
            s = torch.zeros_like(u[..., :1]).expand(2, 5, 4)
            for t in range(length):
                dt = delta[..., t, None]
                s = s * torch.exp(dt * a) + dt * u[..., t, None] * b[:, None, :, t]
                history.append((s * c[:, None, :, t]).sum(dim=2))
            torch.testing.assert_close(scan(u, delta, a, b, c, chunk),
                                       torch.stack(history, dim=-1), rtol=1e-4, atol=3e-5)

    def test_cpu(self):
        self.subsystems("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda(self):
        self.subsystems("cuda")


if __name__ == "__main__":
    unittest.main()
