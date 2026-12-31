"""Run one benchmark split or the original eight-scene example sweep."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/downstream.json')
    p.add_argument('--datasets', help='Comma-separated subset of the chosen protocol')
    p.add_argument('--sampling', choices=['random', 'disjoint'], help='Choose an archived benchmark')
    p.add_argument('--split', choices=range(5), type=int, help='Benchmark split, default 0')
    p.add_argument('--labels-per-class', choices=[5, 10, 15, 20], type=int)
    p.add_argument('--seed', type=int, help='One downstream seed, default 0 for a benchmark')
    p.add_argument('--batch-size', type=int, help='Training batch limit from the recipe unless overridden (default 512)')
    p.add_argument('--gpu', default='0')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    cfg = json.loads(a.config.read_text(encoding='utf-8'))
    if a.batch_size is not None:
        if a.batch_size < 1:
            p.error('--batch-size must be positive.')
        cfg['batch_size'] = a.batch_size
    checkpoint_sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() if a.checkpoint.is_file() else None
    if not a.dry_run and checkpoint_sha is None:
        p.error('Checkpoint does not exist.')
    options = []
    if a.sampling:
        scenes = json.loads((ROOT / 'data/benchmark_splits.json').read_text(encoding='utf-8'))['scenes']
        supported = [name for name, info in scenes.items() if a.sampling == 'random' or 'spatial_counts' in info]
        split = a.split if a.split is not None else 0
        labels = a.labels_per_class if a.labels_per_class is not None else 20
        if a.sampling == 'disjoint' and labels != 20:
            p.error('The disjoint benchmark uses 20 labels per class.')
        seeds = [a.seed if a.seed is not None else 0]
        cfg.update(train_num_perclass=labels, sampling=a.sampling, benchmark_split=split)
        options = ['--sampling', a.sampling, '--split', str(split), '--labels-per-class', str(labels)]
    else:
        if a.split is not None or a.labels_per_class is not None:
            p.error('Specify --sampling when selecting a split or label budget.')
        supported = cfg['datasets']
        seeds = cfg['seeds'] if a.seed is None else [a.seed]
    datasets = [d.strip() for d in a.datasets.split(',')] if a.datasets else supported
    if len(set(datasets)) != len(datasets) or not set(datasets).issubset(supported):
        p.error('Choose unique scenes from ' + ', '.join(supported))
    for ds in datasets:
        for seed in seeds:
            if a.sampling:
                out = a.output.resolve() / a.sampling / f'n{labels}' / f'split{split}' / f'seed{seed}' / ds
            else:
                out = a.output.resolve() / ds / ('run' + str(seed + 1))
            done = out / 'complete.json'
            if done.exists():
                info = json.loads(done.read_text(encoding='utf-8'))
                initial = json.loads((out / 'initial.json').read_text(encoding='utf-8'))
                policy_keys = [k for k in cfg if k not in ('datasets', 'seeds', 'split_seed')]
                if (info.get('epochs') != cfg['epochs'] or initial['args']['ckpt'] != str(a.checkpoint.resolve())
                    or initial['pretrain_sha256'] != checkpoint_sha or initial['args']['seed'] != seed
                    or any(initial['args'].get(k) != cfg[k] for k in policy_keys)):
                    raise ValueError('Existing completion belongs to a different run: ' + str(out))
                print('Already complete:', ds, seed + 1)
                continue
            cmd = [sys.executable, str(ROOT / 'finetune.py'), '--config', str(a.config.resolve()),
                   '--checkpoint', str(a.checkpoint.resolve()), '--data-root', str(a.data_root.resolve()),
                   '--dataset', ds, '--seed', str(seed), '--output', str(out), '--gpu', a.gpu,
                   '--batch-size', str(cfg['batch_size']), *options]
            if a.dry_run:
                print(json.dumps(cmd))
            else:
                subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
