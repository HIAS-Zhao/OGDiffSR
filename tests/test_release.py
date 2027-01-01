"""CPU regression checks. No pretrained networks or downloads required."""

import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from ogdiffsr import sat, tsd
from ogdiffsr.data import aid_names, entries
from ogdiffsr.engine.runtime import align
from ogdiffsr.generator import LRRB, LowRank
from ogdiffsr.loss import objective
from ogdiffsr.metrics import diagnostics, paired, spectral
from ogdiffsr.ogb.calibration import ETA, columns, local_statistics, project, transport
from ogdiffsr.ogb.model import CalibratedOGB, OGB, remove_dc
from scripts.prepare_datasets import degrade, imresize_x4
from scripts.train_ogb import reconstruction_losses, schedule


def setUpModule():
    torch.set_num_threads(2)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_splits(self):
        ids = set()
        for split, count in zip(("train", "val", "test"), (8000, 1000, 1000)):
            names = aid_names(split)
            self.assertEqual(len(set(names)), count)
            self.assertTrue(ids.isdisjoint(names))
            ids.update(names)
        a, b = map(entries, ("risk_fit", "risk_check"))
        self.assertEqual((len(a), len(b)), (180, 120))
        self.assertTrue(set(a).isdisjoint(b))
        self.assertTrue(set(a + b) <= set(aid_names("train")))
        lv = entries("loveda_niqe_valid")
        self.assertEqual(len(lv), 1643)
        self.assertEqual(len(set(lv)), 1643)

    def test_tiles(self):
        parents = defaultdict(list)
        for name in entries("dota_test"):
            parent, box = name.split("__")
            x, y, r, b = map(int, box.split("_"))
            self.assertEqual((r - x, b - y), (512, 512))
            self.assertTrue(
                all(abs(x - i) >= 512 or abs(y - j) >= 512 for i, j in parents[parent])
            )
            parents[parent].append((x, y))
        self.assertEqual((len(parents), sum(map(len, parents.values()))), (864, 18308))

    def test_ogb(self):
        low = torch.rand(1, 3, 12, 16)
        base = torch.rand(1, 3, 48, 64)
        net = OGB()
        self.assertTrue(torch.equal(net(low, base), base))
        for p in net.head.parameters():
            nn.init.normal_(p, std=0.001)
        merged = net.fold()
        torch.testing.assert_close(net(low, base), merged(low, base), atol=3e-7, rtol=0)
        grad = []
        for scaled in [True, False]:
            _, delta, _ = net.residual(low, base, scaled)
            grad.append(torch.autograd.grad(delta.sum(), net.head.feat.bias)[0])
        torch.testing.assert_close(grad[0] * 16, grad[1])
        fake = lambda x, y: (x - y).square().mean(1, keepdim=True)
        loss = reconstruction_losses(net(low, base), base, fake)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(schedule(0, 10, 4, 8, 32, 150, 150).shape, (4, 3, 8))
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            torch.save(merged.state_dict(), p / "ogdiffsr_ogb_folded.pt")
            no_det = CalibratedOGB(p, use_detail=False)
            self.assertEqual(no_det.eta, 0.0)
            torch.testing.assert_close(no_det(low, base), merged(low, base))

    def test_detail(self):
        h = torch.randn(1, 48, 16, 16)
        w = torch.randn(3, 48, 3, 3) * 0.01
        d = remove_dc(F.conv2d(h, w, padding=1))
        self.assertLess(float(F.avg_pool2d(d, 4).abs().max()), 1e-7)
        torch.testing.assert_close(
            w.flatten(1) @ columns(h), d.reshape(3, -1), atol=1e-6, rtol=1e-5
        )

    def test_local_statistics(self):
        metrics = {
            "dino": lambda x: x.square().mean((-2, -1)),
            "psnr": lambda x, y: -10 * torch.log10((x - y).square().mean() + 1e-8),
            "ssim": lambda x, y: (x * y).mean(),
            "lpips": lambda x, y: (x - y).abs().mean(),
        }
        sr, hr = torch.rand(2, 1, 3, 16, 16)
        feature = torch.randn(1, 48, 16, 16)
        weight = torch.rand(3, 48, 3, 3, requires_grad=True)
        coefficient = torch.rand(3)
        gram, jac = local_statistics(metrics, sr, feature, hr, coefficient)
        delta = remove_dc(F.conv2d(feature, weight, padding=1))
        mse = (sr - hr).square().mean() + 1e-8
        q = delta.square().mean() / mse
        torch.testing.assert_close(
            ((weight.flatten(1) @ gram) * weight.flatten(1)).sum(), q
        )
        change = 2 * (sr * delta).mean((-2, -1))
        derivative = torch.autograd.grad((change * coefficient).sum(), weight)[0]
        torch.testing.assert_close(derivative.flatten(1), jac[0])

    def test_solver(self):
        grads = np.zeros((4, 3, 432))
        grads[0, 0, 0] = 1
        grads[1, 0, 1] = 1
        grads[2:, 0, 0] = 0.5
        _, report = project(np.eye(432), grads, ETA)
        self.assertEqual(report["active"], [0])
        self.assertAlmostEqual(report["q"], 1.0)
        self.assertAlmostEqual(
            report["slopes"]["negative_psnr"], -10 * ETA / np.log(10)
        )
        # Ill-conditioned full-rank Gram counterexample (eigenvalue 1e-8)
        diag = np.ones(432, dtype=np.float64)
        diag[1] = 1e-8
        grads_ill = np.zeros((4, 3, 432), dtype=np.float64)
        grads_ill[0, 0, 0] = 1.0
        grads_ill[1, 0, 1] = 1e-4
        kernel_ill, rep_ill = project(np.diag(diag), grads_ill, ETA)
        self.assertEqual(rep_ill["rank"], 432)
        self.assertEqual(kernel_ill.shape, (3, 48, 3, 3))
        self.assertLessEqual(rep_ill["psnr_loss_upper_db"], 1e-9)

    def test_solver_active_sets(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(432, 432)) * 0.05
        gram = a.T @ a + np.eye(432)
        grads = rng.normal(size=(4, 3, 432)) * 0.1
        grads[0] = -np.abs(grads[0]) - 0.5
        grads[1] = 0.2
        kernel, report = project(gram, grads, ETA)
        self.assertEqual(kernel.shape, (3, 48, 3, 3))
        self.assertAlmostEqual(report["q"], 1.0, places=6)
        self.assertLessEqual(report["psnr_loss_upper_db"], 1e-7)
        self.assertLessEqual(report["slopes"]["negative_ssim"], 1e-7)
        self.assertLessEqual(report["slopes"]["lpips"], 1e-7)

    def test_frechet_gradient(self):
        rng = np.random.default_rng(42)
        x, y, d = rng.normal(size=(3, 40, 6))
        g, _ = transport(x, y)

        def value(t):
            return transport(x + t * d, y)[1]["train_dino_fd"]

        self.assertAlmostEqual(
            (g * d).sum() / len(x), (value(1e-5) - value(-1e-5)) / 2e-5, places=6
        )
        g_id, rep_id = transport(x, x)
        self.assertEqual(rep_id["train_dino_fd"], 0.0)
        self.assertLess(np.abs(g_id).max(), 1e-10)

    def test_sat(self):
        low = torch.rand(1, 3, 32, 32)
        up = F.interpolate(low, scale_factor=4, mode="bicubic").clamp(0, 1)
        mask, ids = sat.routing(up, low)
        self.assertEqual(tuple(ids.shape), (1, 256))
        self.assertTrue((mask | ~sat.edges(low)).all())
        sr = torch.rand_like(up, requires_grad=True)
        loss = sat.sat_loss(sr, torch.rand_like(up), up, low, torch.randn_like(up))
        loss.backward()
        self.assertTrue(torch.isfinite(sr.grad).all() and sr.grad.norm() > 0)

    def test_tsd(self):
        decoder = SimpleNamespace(
            conv_out=nn.Conv2d(128, 3, 3, padding=1),
            up_blocks=[
                SimpleNamespace(resnets=[SimpleNamespace(conv1=nn.Conv2d(512, 512, 1))])
            ],
        )
        net = tsd.TSD(decoder)
        q = net.gate.basis
        torch.testing.assert_close(q @ q.T, torch.eye(27), atol=1e-6, rtol=0)
        feature = torch.rand(1, 128, 32, 32)
        raw = F.conv2d(feature, decoder.conv_out.weight, padding=1)
        proj = tsd.project(feature, q)
        torch.testing.assert_close(
            raw, F.conv2d(proj, net.gate.folded, padding=1), atol=2e-6, rtol=0
        )
        z = torch.randn(1, 512, 16, 16, requires_grad=True)
        lr = torch.rand(1, 3, 32, 32)
        mod = net.spectral(z, lr)
        self.assertTrue(torch.equal(z, mod))
        mod.square().mean().backward()
        self.assertTrue(torch.isfinite(net.beta.grad).all())
        z_const = torch.ones(1, 512, 16, 16, requires_grad=True)
        net.zero_grad(set_to_none=True)
        net.spectral(z_const, torch.zeros_like(lr)).sum().backward()
        self.assertTrue(torch.isfinite(z_const.grad).all())
        guided = net.gate(proj, torch.zeros_like(proj), raw, lr[:, :, :8, :8])
        self.assertTrue(torch.equal(guided, raw.clamp(-1, 1)))
        branch = tsd.scale_backward(z, 1 / 64)
        self.assertEqual(torch.autograd.grad(branch.sum(), z)[0].mean().item(), 1 / 64)
        self.assertEqual(
            torch.autograd.grad(tsd.scale_backward(branch, 64).sum(), z)[0]
            .mean()
            .item(),
            1,
        )

    def test_joint(self):
        low = torch.rand(1, 3, 16, 16) * 2 - 1
        up = F.interpolate(low, scale_factor=4, mode="bicubic")
        stock = torch.rand_like(up, requires_grad=True)
        gain = tsd.IntegerGain()
        gain.coefficients.data.fill_(0.002)
        guided, trace = gain(stock, (low + 1) / 2)
        delta = tsd.pil_codes(guided) - tsd.pil_codes(stock)
        self.assertLessEqual(delta.abs().max(), 3)
        loss = objective(
            (stock, guided, trace),
            torch.rand_like(up),
            up,
            low,
            lambda x, y: (x - y).square().mean(1, keepdim=True),
            3000,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(gain.coefficients.grad).all())

    def test_generator(self):
        layer = nn.Conv2d(4, 4, 3, padding=1)
        x = torch.randn(1, 4, 12, 12)
        initial = layer(x)
        lora = LowRank(layer)
        layer.register_forward_hook(lora.add_residual)
        self.assertTrue(torch.equal(layer(x), initial))
        layer(x).sum().backward()
        self.assertGreater(lora.up.weight.grad.norm(), 0)
        self.assertEqual(LRRB(8)(torch.cat((x, x), 1)).abs().max(), 0)

    def test_byte_alignment_and_degradation(self):
        x, y = torch.rand(2, 1, 3, 96, 96) * 2 - 1
        self.assertTrue(torch.equal(align(x, y, True), align(x, y, False)))
        im = Image.new("RGB", (64, 64), (100, 100, 100))
        self.assertEqual(degrade(im, "1").tobytes(), degrade(im, "1").tobytes())
        self.assertNotEqual(degrade(im, "1").tobytes(), degrade(im, "2").tobytes())
        lr_aid = imresize_x4(im)
        self.assertEqual(lr_aid.size, (16, 16))
        self.assertTrue(np.all(np.asarray(lr_aid) == 100))

    def test_metrics(self):
        low = torch.zeros(1, 3, 32, 32)
        low[..., 16:] = 1
        hr = torch.rand(1, 3, 128, 128)
        d = diagnostics(hr, hr, low)
        self.assertEqual(d["bf1_1px"], 100)
        self.assertAlmostEqual(d["edge_cos"], 1, places=5)
        self.assertEqual(d["anti_phase_pct"], 0)
        self.assertEqual(d["texture_rank"], 0)
        img = np.full((8, 8, 3), 128, np.uint8)
        self.assertEqual(spectral(img, img), (0, 0, 0))
        for ids in (["a", "b", "c"], ["a__0", "a__1", "b__0"]):
            rows = [{"id": i, "psnr": 2.0} for i in ids]
            ref = [{"id": i, "psnr": 1.0} for i in reversed(ids)]
            self.assertEqual(paired(rows, ref)["psnr"]["lower"], 1.0)
