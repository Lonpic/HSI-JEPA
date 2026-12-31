"""Generate the paper's shared wavelength grid from locally supplied datasets."""
import argparse
import json
import os
from pathlib import Path

DATASETS = 'LongKou,HanChuan,Botswana,HongHu,Loukia,Dioni,Berlin,Houston13,Indian,Salinas,KSC'


def select_datasets(value):
    """Resolve the two named groups while retaining the original comma-list syntax."""
    group = value.strip().lower()
    if group == 'all':
        return [*DATASETS.split(','), 'WashingtonDCMall']
    if group == 'evaluation':
        metadata = Path(__file__).resolve().parent / 'data' / 'benchmark_splits.json'
        return list(json.loads(metadata.read_text(encoding='utf-8'))['scenes'])
    names = [name.strip() for name in value.split(',')]
    if not all(names) or any(name.lower() in ('all', 'evaluation') for name in names):
        raise argparse.ArgumentTypeError('Choose all, evaluation, or a comma-separated list of scene names.')
    return names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--datasets', type=select_datasets, default=DATASETS,
                   help='all (12 scenes), evaluation (9 scenes), or comma-separated names. '
                        'The default prepares the original 11 scenes without Washington DC Mall.')
    p.add_argument('--row-chunk', type=int, default=64)
    a = p.parse_args()
    os.environ['HSI_DATA_ROOT'] = str(a.data_root.resolve())
    from hsi_jepa.build_offline_pchip import process_one_dataset
    for dataset in a.datasets:
        process_one_dataset(dataset=dataset, center_min_nm=350., center_max_nm=2500.,
                            out_chans=128, row_chunk=a.row_chunk)


if __name__ == '__main__':
    main()
