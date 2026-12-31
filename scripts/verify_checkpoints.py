"""Verify released pretraining files against the recorded hashes, recipes and state layouts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify_recipe(row, recipe, ck):
    """Match the embedded training metadata to the selected recipe."""
    condition = recipe['condition']
    recorded = ck['run_config']['condition']
    if recipe['model'] != row['model'] or not ck['args'].get('use_sbgr'):
        raise ValueError('Mismatched model or gradient method')
    for field in ('gradient_method', 'sbgr_correction_multiplier', 'mse_weight', 'lambda_relation', 'kernel', 'seed'):
        if field not in recorded or recorded[field] != condition[field]:
            raise ValueError(f'Checkpoint and recipe disagree on {field}')


def main():
    manifest = json.loads((ROOT / 'checkpoints/manifest.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path, help='Optional JSON verification output')
    parser.add_argument('--model', choices=['plr', 'ssm'], action='append',
                        help='Repeat to select multiple models. Checks both by default.')
    args = parser.parse_args()
    import torch
    from hsi_jepa.models_hsi_jepa import IJepaHSI, ModelInputCfg, MaskCfg
    torch.set_num_threads(2)
    checks = []
    for row in manifest['checkpoints']:
        if row['model'] not in (args.model or ['ssm', 'plr']):
            continue
        path = ROOT / 'checkpoints' / row['filename']
        if not path.is_file():
            raise FileNotFoundError('Missing checkpoint: ' + str(path))
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size != row['bytes'] or sha != row['sha256']:
            raise ValueError('Checkpoint hash mismatch: ' + row['filename'])
        ck = torch.load(path, map_location='cpu', weights_only=False)
        recipe = json.loads((ROOT / row['config']).read_text())
        expected = recipe['hyperparameters']
        if (ck['epoch'] != 35 or expected['epochs'] != 35 or ck['successful_updates'] != 10920
                or ck['datasets'] != expected['datasets'].split(',')
                or not (ck['args']['seed'] == expected['seed'] == row['pretraining_seed'] == recipe['condition']['seed'])):
            raise ValueError('Pretraining metadata mismatch: ' + row['filename'])
        verify_recipe(row, recipe, ck)
        cfg = ModelInputCfg(**ck['input_cfg'])
        model = IJepaHSI(cfg, MaskCfg(**ck['mask_cfg']), ck['datasets'],
                         {s: cfg.in_chans for s in ck['datasets']}, expected['ema_momentum'])
        components = ['encoder', 'predictor', 'target_encoder']
        for component in components:
            getattr(model, component).load_state_dict(ck[component], strict=True)
        model.eval()
        x = torch.zeros(1, cfg.in_chans, cfg.windowsize, cfg.windowsize)
        with torch.no_grad():
            tokens = model.encoder(x, None, ck['datasets'][0])
            target = model.target_encoder(x, None, ck['datasets'][0])
            adapted = model.predictor.forward_adapt(tokens)
        for name, output in zip(components, (tokens, adapted, target)):
            if output.shape != (1, 81, 128) or not torch.isfinite(output).all():
                raise ValueError(f"Invalid {name} output: {row['filename']}")
        checks.append({'model': row['model'], 'sha256': sha, 'bytes': path.stat().st_size,
                       'pretraining_seed': expected['seed'], 'strict_components': components, 'forward_shape': list(tokens.shape)})
    if {c['model'] for c in checks} != set(args.model or ['ssm', 'plr']):
        raise ValueError('Missing manifest entries for requested checkpoints')
    result = {'state': 'passed', 'device': 'cpu', 'torch': torch.__version__, 'checks': checks}
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
