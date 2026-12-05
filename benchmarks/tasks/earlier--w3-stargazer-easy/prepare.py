"""Prepare the source release's Easy-tier synthetic radial-velocity tasks."""

import csv
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path

from stargazer.config import Task
from stargazer.env import RvEnv


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'source/benchmark.jsonl'


def compact(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def make_records():
    with DATA.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            if row['subset'] != 'synthetic' or row['truth_difficulty'] > 2:
                continue
            task = Task.from_json(line)
            env = RvEnv(task=task, submission_mode='params_and_model', max_steps=1)
            observed, _ = env.reset()
            columns = ('times_days', 'rvs_ms', 'sigmas_ms', 'instruments')
            velocities = '\n'.join([
                'time_days,radial_velocity_m_per_s,uncertainty_m_per_s,instrument',
                *(','.join(map(str, values)) for values in zip(
                    *(observed[name] for name in columns), strict=True)),
            ])
            yield {
                'id': task.task_id, 'source_task': task.task_id,
                'star_mass': observed['meta']['star_mass_sun'],
                'radial_velocities': velocities,
                'submission': compact({'planets': [asdict(p) for p in env.task.config.planets]}),
            }


def source_file(path):
    with path.open('rb') as handle:
        return {'path': path.relative_to(ROOT).as_posix(),
                'sha256': file_digest(handle, 'sha256').hexdigest()}


def main():
    records = list(make_records())
    if len(records) != 20:
        raise ValueError(f'Expected the 20 published Easy-tier tasks, found {len(records)}')
    with (ROOT / 'records.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

    card = {
        'id': ROOT.name, 'title': 'Stargazer Easy radial velocity inference',
        'version': '1', 'domain': 'Earth, space and physical systems', 'track': 'direct',
        'record_type': 'astronomy', 'question': 'infer',
        'source': {
            'name': 'Stargazer', 'url': 'https://arxiv.org/html/2604.15664',
            'data_url': 'https://huggingface.co/datasets/liuxinge/Stargazer/resolve/main/data/default/train.jsonl',
            'licence': 'CC BY 4.0 data and MIT evaluator code',
            'access': 'public', 'retrieved': '2026-11-23',
            'files': [source_file(path) for directory in ('source', 'stargazer')
                      for path in sorted((ROOT / directory).iterdir()) if path.is_file()],
        },
        'unit': 'A simulated stellar radial-velocity series',
        'context': ('The time column is days from the orbital reference epoch. Radial velocities and '
                    'their measurement uncertainties are in meters per second. Each instrument may '
                    'have its own constant velocity offset.'),
        'question_text': ('How many planets orbit this star, and what orbital parameters best '
                          'account for the measured radial velocities?'),
        'observations': [
            {'name': 'Stellar mass in solar masses', 'kind': 'value', 'column': 'star_mass'},
            {'name': 'Radial velocity measurements', 'kind': 'text', 'column': 'radial_velocities'},
        ],
        'target': {
            'column': 'submission', 'type': 'structured', 'format': 'json', 'max_chars': 20000,
            'instructions': ('Return a JSON object with a planets array. Each planet has P_days '
                             '(orbital period in days), m_sin_i_mjup (minimum mass in Jupiter masses), '
                             'e (eccentricity), omega_rad (argument of periastron in radians), and '
                             'l_rad (mean longitude at time zero in radians). Use an empty array '
                             'if your fit has no planets. You may include a noise object with '
                             'sigma_jitter_ms in meters per second.'),
        },
        'metric': {'id': 'native', 'name': 'Stargazer pass rate', 'direction': 'higher',
                   'best': 1, 'missing': 0,
                   'scorer': {'argv': ['.venv/bin/python', 'scorer.py'], 'aggregation': 'mean',
                              'columns': ['source_task']}},
        'split': {'kind': 'official', 'description': 'Published Easy synthetic tier in Table 1',
                  'test_units_total': len(records), 'sample': len(records), 'seed': 20261123},
        'bars': {
            'specialist': {'name': 'Classical Pipeline', 'score': 0.95,
                           'locator': 'Table 1 and the Baselines without LLMs paragraph',
                           'snippet': 'Both achieve 95.0% on Easy',
                           'url': 'https://arxiv.org/html/2604.15664'},
            'floor': {'kind': 'zero-planet model',
                      'answers': {'strategy': 'constant', 'value': {'planets': []}}},
            'human': None,
        },
        'comparability': ('All 20 published Easy-tier simulated tasks. Uses the official environment’s '
                          'RV-only conversion and the same one-submission pass criterion as the Classical '
                          'Pipeline. The direct adapter presents the complete numeric record and skips '
                          'interactive evaluator feedback used by the paper’s language-model agents. '
                          'No archived per-task Classical Pipeline submissions were found.'),
    }
    (ROOT / 'card.json').write_text(json.dumps(card, indent=2, ensure_ascii=False) + '\n',
                                     encoding='utf-8')


if __name__ == '__main__':
    main()
