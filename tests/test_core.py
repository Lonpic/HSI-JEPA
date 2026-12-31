"""Numerical contracts that protect the extracted scientific implementation."""
import argparse
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from hsi_jepa.ssm import make_torch_kernels, ssm_loss
from hsi_jepa.objective import combine_losses
from hsi_jepa.training import sbgr_merge
from hsi_jepa.models_hsi_jepa import IJepaHSI, ModelInputCfg, MaskCfg
from hsi_jepa.sampling import StatefulRandomSampler
from hsi_jepa.initialization import make_model
from hsi_jepa.common import seed_all

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class ScientificContracts(unittest.TestCase):
    def test_ssm_scalar_and_gradient_against_literal_pairs(self):
        torch.manual_seed(19)
        pred = torch.randn(2, 5, 8, requires_grad=True)
        target = torch.randn_like(pred, requires_grad=True)
        ids = torch.tensor([[0, 7, 13, 40, 80], [2, 12, 27, 39, 75]])
        kernel, _ = make_torch_kernels([0.463], 'cpu')
        measured = ssm_loss(pred, target, ids, kernel[0])
        err = pred - target.detach()
        w = kernel[0][ids[:, :, None], ids[:, None, :]]
        w = w / w.sum((1, 2), keepdim=True)
        literal = (0.5 * w * (err[:, :, None, :] - err[:, None, :, :]).square().mean(-1)).sum((1, 2)).mean()
        torch.testing.assert_close(measured, literal, rtol=2e-6, atol=2e-6)
        g = torch.autograd.grad(measured, (pred, target), retain_graph=True, allow_unused=True)
        direct = torch.autograd.grad(literal, pred)[0]
        torch.testing.assert_close(g[0], direct, rtol=2e-6, atol=2e-6)
        self.assertIsNone(g[1])
        constant = target.detach() + torch.ones_like(target)
        self.assertLess(abs(float(ssm_loss(constant, target, ids, kernel[0]))), 2e-6)

    def test_pure_ssm_does_not_backpropagate_pointwise_loss(self):
        mse = torch.tensor(2., requires_grad=True)
        relation = torch.tensor(3., requires_grad=True)
        grads = torch.autograd.grad(combine_losses(mse, relation, 0., 1.), (mse, relation), allow_unused=True)
        self.assertIsNone(grads[0]); self.assertEqual(grads[1].item(), 1.)

    def test_sbgr_keeps_private_adapter_scale(self):
        tasks = [[torch.tensor([1., 0.]), torch.tensor([3.]), torch.tensor([0.])],
                 [torch.tensor([-.5, 1.]), torch.tensor([0.]), torch.tensor([4.])]]
        merged, info = sbgr_merge(tasks, ['a', 'b'])
        self.assertTrue(torch.isfinite(merged[0]).all())
        self.assertEqual(merged[1].item(), 3.)
        self.assertEqual(merged[2].item(), 4.)
        self.assertEqual(info['sbgr/shared_params'], 1.)

    def test_sampler_restores_remaining_indices(self):
        torch.manual_seed(11)
        sampler = StatefulRandomSampler(range(17))
        iterator = iter(sampler)
        consumed = [next(iterator) for _ in range(6)]
        saved = sampler.state_dict()
        expected = list(iterator)
        restored = StatefulRandomSampler(range(17)); restored.load_state_dict(saved)
        self.assertEqual(list(iter(restored)), expected)
        self.assertEqual(sorted(consumed + expected), list(range(17)))

    def test_mae_pairing_preserves_encoder_and_post_initialization_rng(self):
        cfg = argparse.Namespace(**json.loads((ROOT / 'configs/ssm.json').read_text())['hyperparameters'])
        sources = cfg.datasets.split(',')
        seed_all(cfg.seed)
        jepa, _ = make_model(cfg, sources, 'jepa')
        expected_rng = torch.get_rng_state().clone()
        seed_all(cfg.seed)
        mae, _ = make_model(cfg, sources, 'mae')
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        for key, value in jepa.encoder.state_dict().items():
            self.assertTrue(torch.equal(value, mae.encoder.state_dict()[key]), key)

    def test_small_jepa_backward_teacher_is_detached(self):
        torch.manual_seed(7)
        cfg = ModelInputCfg(windowsize=9, vit_patch_size=3, embed_dim=16, num_heads=4,
            enc_depth=1, pred_depth=1, pred_embed_dim=24, in_chans=8, hid_chans=8,
            num_centers=8, post_out_chans=8)
        model = IJepaHSI(cfg, MaskCfg(3, 3), ['demo'], {'demo': 8}, .996)
        model.set_mask_ratio(.6)
        x = torch.randn(2, 8, 9, 9)
        e, p = model.sample_masks(2)
        ie, ip = torch.stack(e), torch.stack(p)
        target = model.forward_target(x, None, ip, 'demo')
        _, prediction = model.forward_context(x, None, ie, ip, 'demo')
        ((prediction - target) ** 2).mean().backward()
        self.assertFalse(target.requires_grad)
        self.assertTrue(any(p.grad is not None for p in model.encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))



if __name__ == '__main__':
    unittest.main()
