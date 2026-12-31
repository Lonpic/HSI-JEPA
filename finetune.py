"""Run the paper's frozen-encoder supervised adaptation protocol."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def command_options(cfg):
    options = []
    for key, value in cfg.items():
        if key in ('datasets', 'seeds', 'split_seed'):
            continue
        if isinstance(value, bool):
            if value:
                options.append('--' + key)
        elif value is not None:
            options.extend(['--' + key, str(value)])
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/downstream.json')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sampling', choices=('random', 'disjoint'), help='Use the archived benchmark splits')
    parser.add_argument('--split', type=int, choices=range(5), help='Label split, independent of --seed')
    parser.add_argument('--labels-per-class', type=int, choices=(5, 10, 15, 20))
    parser.add_argument('--smoke-epochs', type=int, default=0)
    parser.add_argument('--batch-size', type=int, help='Override the recipe batch size (changes the training trajectory)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error('--batch-size must be positive.')
        cfg['batch_size'] = args.batch_size
    split = cfg.get('split_seed', 0) if args.split is None else args.split
    if split not in range(5):
        parser.error('Expected a split from 0 to 4.')
    if args.labels_per_class is not None:
        cfg['train_num_perclass'] = args.labels_per_class
    if args.sampling or args.split is not None or args.labels_per_class is not None or split:
        from hsi_jepa.data_read import canonical_dataset_name
        scene = canonical_dataset_name(args.dataset)
        meta = json.loads((ROOT / 'data/benchmark_splits.json').read_text(encoding='utf-8'))['scenes']
        if scene not in meta:
            parser.error(f'No evaluation splits for {scene}.')
        if args.sampling == 'disjoint' and ('spatial_counts' not in meta[scene] or cfg['train_num_perclass'] != 20):
            parser.error('Disjoint sampling covers eight scenes excluding Indian Pines, at 20 labels per class.')
        cfg['sampling'] = args.sampling or 'random'
        cfg['benchmark_split'] = split
    if args.smoke_epochs < 0 or args.smoke_epochs > cfg['epochs']:
        parser.error('--smoke-epochs must be between zero and the configured training length.')
    options = command_options(cfg) + ['--ckpt', str(args.checkpoint.resolve()), '--dataset', args.dataset,
              '--seed', str(args.seed), '--output', str(args.output.resolve()), '--stop_after', str(args.smoke_epochs)]
    if args.dry_run:
        print(json.dumps({'entry': 'hsi_jepa.finetune', 'arguments': options}, indent=2))
        return
    if not args.checkpoint.is_file():
        parser.error('Checkpoint does not exist. See checkpoints/README.md.')
    os.environ['HSI_DATA_ROOT'] = str(args.data_root.resolve())
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    from hsi_jepa.finetune import main as run
    sys.argv = ['finetune'] + options
    run()


if __name__ == '__main__':
    main()
