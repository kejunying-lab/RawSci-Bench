"""Map the complete m-BigEarthNet test partition to lossless RGB records."""

import csv
from hashlib import file_digest
import json
from pathlib import Path
import pickletools


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'source'
ARCHIVE = ('https://huggingface.co/datasets/recursix/geo-bench-1.0/resolve/main/'
           'classification_v1.0/m-bigearthnet.zip')
RESULTS = 'https://github.com/ServiceNow/geo-bench/blob/main/baseline_classification_results.csv'


def class_names():
    # Read literal strings from the archive metadata without unpickling it.
    ops = list(pickletools.genops((SOURCE / 'task_specs.pkl').read_bytes()))
    start = next(i for i, (_, value, _) in enumerate(ops) if value == 'class_name')
    end = next(i for i, (_, value, _) in enumerate(ops) if value == 'eval_metrics')
    names = [value for op, value, _ in ops[start + 1:end]
             if op.name in ('SHORT_BINUNICODE', 'BINUNICODE')]
    if len(names) != 43 or len(set(names)) != 43:
        raise ValueError('The official task spec must declare 43 distinct land-cover classes')
    return names


def specialist_bar():
    with (SOURCE / 'baseline_classification_results.csv').open(newline='') as handle:
        rows = [row for row in csv.DictReader(handle)
                if row['dataset'] == 'm-bigearthnet' and row['backbone'] == 'SwinV2-T-timm'
                and row['partition name'] == '1.00x train' and row['in chans'] == '3'
                and row['experiment type'] == 'seeded runs' and row['seed'] == '0']
    row, = rows
    return {'name': row['backbone'], 'score': float(row['test metric']),
            'locator': f'Official baseline CSV row ID {row[""]} for seed 0 and 1.00x train',
            'snippet': row['test metric'], 'url': RESULTS}


def source_file(path):
    with path.open('rb') as handle:
        return {'path': path.relative_to(ROOT).as_posix(),
                'sha256': file_digest(handle, 'sha256').hexdigest()}


def main():
    ids = json.loads((SOURCE / 'default_partition.json').read_text())['test']
    full_train = json.loads((SOURCE / 'dataset-1.00x_train_partition.json').read_text())
    if ids != full_train['test']:
        raise ValueError('The full-training baseline and the official test partition differ')
    labels = json.loads((SOURCE / 'label_stats.json').read_text())
    names = class_names()
    records = []
    for index, item in enumerate(ids, 1):
        label = labels[item]
        if len(label) != len(names) or any(bit not in (0, 1) for bit in label):
            raise ValueError(f'Invalid official label for {item}')
        records.append({'id': item, 'tile': f'tile-{index:04}.png', 'display': f'display-{index:04}.png',
                        'classes': json.dumps([pos for pos, bit in enumerate(label, 1) if bit])})
    if len(records) != 1000:
        raise ValueError(f'Expected 1000 test units, found {len(records)}')
    with (ROOT / 'records.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

    category_list = '\n'.join(f'{i}. {name}' for i, name in enumerate(names, 1))
    card = {
        'id': ROOT.name, 'title': 'GEO-Bench land cover classification', 'version': '1',
        'domain': 'Earth, space and physical systems', 'record_type': 'geoscience',
        'question': 'infer', 'track': 'direct',
        'source': {'name': 'GEO-Bench m-BigEarthNet', 'url': 'https://arxiv.org/html/2306.03831',
                   'data_url': ARCHIVE, 'licence': 'CDLA-Permissive-1.0', 'access': 'public',
                   'retrieved': '2026-11-23',
                   'files': [source_file(path) for path in sorted(SOURCE.iterdir())]},
        'unit': 'One Sentinel-2 image tile',
        'context': ('Each 120 by 120 pixel tile has red, green, and blue bands at 10 m spatial '
                    'resolution. More than one land-cover class can occur in a tile.'),
        'question_text': 'Which land-cover classes occur in this tile?',
        'observations': [
            {'name': 'Sentinel-2 RGB tile', 'kind': 'image', 'column': 'tile',
             'describe': 'Red, green, and blue bands stored as 16-bit RGB pixels.'},
            {'name': 'Contrast-adjusted view', 'kind': 'image', 'column': 'display',
             'describe': 'The same pixels rendered for visual inspection.'},
        ],
        'target': {'column': 'classes', 'type': 'structured', 'format': 'json',
                   'instructions': ('Return a JSON array of the numbers of all classes that apply. '
                                    'Include each class at most once.\n' + category_list)},
        'metric': {'id': 'native', 'name': 'Global micro-averaged multilabel F1', 'direction': 'higher',
                   'best': 1, 'missing': 0,
                   'scorer': {'argv': ['.venv/bin/python', 'scorer.py'], 'aggregation': 'pooled'}},
        'split': {'kind': 'official', 'description': 'The published m-BigEarthNet test partition',
                  'test_units_total': len(records), 'sample': 40, 'seed': 20261123, 'strata': 'classes'},
        'bars': {'specialist': specialist_bar(), 'human': None,
                 'floor': {'kind': 'no positive labels', 'answers': {'strategy': 'constant', 'value': []}}},
        'comparability': ('First classification dataset in Table 1 and the RGB protocol in §6.2.2. '
                          'Original red, green, and blue digital values are preserved in a lossless '
                          'image. A second image uses a common upper bound from the source band statistics '
                          'and gamma correction to make the same tile visible at standard display gain. '
                          'The baseline used the full official split and 100% of the training '
                          'data. This conversion scores a seeded 40-tile sample on the same raw F1 scale '
                          'as the official baseline CSV. The paper also plots a normalized across-seed '
                          'summary. Invalid answers receive no credit on any of the 43 label decisions. '
                          'The published baseline CSV provides aggregate scores by seed.'),
    }
    (ROOT / 'card.json').write_text(json.dumps(card, indent=2, ensure_ascii=False) + '\n',
                                     encoding='utf-8')


if __name__ == '__main__':
    main()
