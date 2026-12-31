"""Pretrain HSI-SSM-JEPA, HSI-PLR-JEPA, or the reconstruction control."""
import argparse
import json
import os
from pathlib import Path
from hsi_jepa.objective import resolve_sbgr

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/ssm.json')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', default='0', help='One physical CUDA device index')
    parser.add_argument('--smoke-updates', type=int, default=0,
                        help='Short engineering run in a separate output directory')
    parser.add_argument('--dry-run', action='store_true', help='Print the resolved recipe without training')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if config['condition']['seed'] != config['hyperparameters']['seed']:
        parser.error('Condition and hyperparameter initialization must agree.')
    if config['condition']['objective'] not in ('jepa', 'mae'):
        parser.error('Unsupported objective.')
    hp = config['hyperparameters']
    fixed = {'windowsize':27, 'vit_patch_size':3, 'in_chans':128,
             'embed_dim':128, 'num_heads':8, 'enc_depth':6, 'pred_depth':3,
             'pred_embed_dim':192, 'post_out_chans':128, 'num_centers':128}
    for key, expected in fixed.items():
        if key in hp and hp[key] != expected:
            parser.error(f'The recorded architecture requires {key}={expected}.')
    if hp['pretrain_objective'] != config['condition']['objective']:
        parser.error('The recipe contains inconsistent objectives.')
    if hp.get('disable_spec_aug') or hp.get('disable_valid_support_mask'):
        parser.error('This recorded pretraining path requires context augmentation and support masks.')
    if config['condition']['gradient_method'] not in ('sbgr','mean','pcgrad','cagrad'):
        parser.error('Unsupported gradient method.')
    try:
        resolve_sbgr(config['condition'])
    except ValueError as exc:
        parser.error(str(exc))
    if args.smoke_updates < 0:
        parser.error('--smoke-updates must be nonnegative.')
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    os.environ['HSI_DATA_ROOT'] = str(args.data_root.resolve())
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import torch
    if not torch.cuda.is_available():
        parser.error('Pretraining requires CUDA. CPU numerical checks: python -m unittest discover -s tests -v')
    args.config = str(args.config.resolve())
    args.metadata = str(ROOT / 'configs/gsd_metadata.json')
    args.output = str(args.output.resolve())
    args.arm = 'C'
    args.probe = args.smoke_updates > 0
    args.probe_updates = args.smoke_updates
    if config['condition']['objective'] == 'mae':
        from hsi_jepa.pretrain_mae import train
    else:
        from hsi_jepa.pretrain_jepa import train
    train(args)


if __name__ == '__main__':
    main()
