"""Exercise adaptation, the stage boundary, resume, and standalone inference on synthetic CPU data."""
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

import hsi_jepa.finetune as ft
from hsi_jepa.models_hsi_jepa import IJepaHSI, ModelInputCfg, MaskCfg


class DownstreamIntegration(unittest.TestCase):
    def test_aliases_keep_the_pretrained_adapter_identity(self):
        # These aliases already loaded data successfully, but previously created
        # an unseen adapter instead of reusing the frozen pretrained one.
        for alias, expected in [('WHU-Hi-LongKou', 'LongKou'), ('casi', 'Houston13'),
                                ('houston_13', 'Houston13'), ('IndianPines', 'Indian')]:
            with self.subTest(alias=alias):
                self.assertEqual(ft.dataset_key(alias), expected)

    def test_stage_boundary_resume_and_inference(self):
        torch.set_num_threads(2)
        cfg = ModelInputCfg(windowsize=9, vit_patch_size=3, embed_dim=16, num_heads=4,
            enc_depth=1, pred_depth=1, pred_embed_dim=24, in_chans=8, hid_chans=8,
            num_centers=8, post_out_chans=8)
        torch.manual_seed(8)
        model = IJepaHSI(cfg, MaskCfg(3, 3), ['LongKou'], {'LongKou': 8}, .996)
        rng = np.random.RandomState(6)
        train = rng.rand(4, 9, 9, 8).astype(np.float32)
        val = rng.rand(2, 9, 9, 8).astype(np.float32)
        indices = [np.array([[4,4],[4,5],[4,6],[4,7]]), np.array([[5,4],[5,5],[5,6],[5,7]])]
        data = (train, np.array([0,1,0,1]), val, np.array([0,1]), np.array([2,2]),
                np.array([1,1]), None, None, indices, rng.rand(17,17,8).astype(np.float32))
        with tempfile.TemporaryDirectory(prefix='hsijepa_readout_test_') as folder:
            base = Path(folder); ck = base / 'synthetic_pretrain.pt'; out = base / 'adapt'
            torch.save({'epoch':35, 'pretrain_objective':'jepa', 'input_cfg':asdict(cfg),
                'encoder':model.encoder.state_dict(), 'predictor':model.predictor.state_dict(),
                'ds_meta':{'LongKou':{'in_chans':8}}}, ck)
            argv = ['finetune', '--ckpt', str(ck), '--dataset', 'Indian', '--output', str(out),
                    '--use_offline_pchip', '--stop_after', '30']
            with patch.object(sys, 'argv', argv), patch.object(ft, 'validate_dataset_files'), \
                    patch.object(ft, 'readdata', return_value=data), patch('torch.cuda.is_available', return_value=False), \
                    redirect_stdout(io.StringIO()):
                ft.main()
            state = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
            self.assertEqual(state['epoch'], 30)
            self.assertTrue(all(not x['predictor_trainable'] for x in state['history']))
            pred_before = {k:v.clone() for k,v in state['predictor'].items()}
            argv[-1] = '32'
            with patch.object(sys, 'argv', argv), patch.object(ft, 'validate_dataset_files'), \
                    patch.object(ft, 'readdata', return_value=data), patch('torch.cuda.is_available', return_value=False), \
                    redirect_stdout(io.StringIO()):
                ft.main()
            state = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
            self.assertEqual(len(state['history']), 32)
            self.assertTrue(state['history'][30]['predictor_trainable'])
            self.assertTrue(any(not torch.equal(v, pred_before[k]) for k,v in state['predictor'].items()))
            for key, value in model.encoder.state_dict().items():
                if not key.startswith('post.'):
                    self.assertTrue(torch.equal(value, state['encoder'][key]), key)

            # Validate that the new metadata reconstructs an actual classifier.
            import evaluate
            import hsi_jepa.data_read as dr
            import hsi_jepa.evaluation as ev
            def synthetic_evaluator(classifier, _image, _indices, batch_size, *_):
                self.assertEqual(batch_size, 1)
                with torch.no_grad():
                    logits = classifier(torch.from_numpy(val.transpose(0,3,1,2)))
                self.assertEqual(tuple(logits.shape), (2,2))
                self.assertTrue(torch.isfinite(logits).all())
                return [None,100.,100.,1.,np.array([0,1]),np.array([0,1]),np.array([[4,6],[5,6]]),np.eye(2,dtype=int)]
            evalout = base / 'eval'
            with patch.object(sys, 'argv', ['evaluate', '--checkpoint', str(out/'latest.pt'),
                    '--data-root', str(base), '--output', str(evalout), '--batch-size', '1']), \
                    patch.object(dr,'readdata',return_value=data), patch.object(ev,'test_batch',side_effect=synthetic_evaluator), \
                    patch('torch.cuda.is_available',return_value=False), redirect_stdout(io.StringIO()):
                evaluate.main()
            self.assertTrue((evalout/'metrics.json').is_file())


if __name__ == '__main__':
    unittest.main()
