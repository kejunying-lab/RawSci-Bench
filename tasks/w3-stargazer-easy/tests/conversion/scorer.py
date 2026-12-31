"""Run the published Stargazer pass criterion for one submitted system."""

from functools import cache
from pathlib import Path

from rawbench_scorer import main
from stargazer.config import Task
from stargazer.env import RvEnv


@cache
def tasks_by_id():
    path = Path(__file__).resolve().parent / 'source/benchmark.jsonl'
    tasks = (Task.from_json(line) for line in path.read_text().splitlines())
    return {task.task_id: task for task in tasks}


def score_unit(unit):
    task = tasks_by_id()[unit['meta']['source_task']]
    env = RvEnv(task=task, submission_mode='params_and_model', max_steps=1)
    env.reset()
    try:
        _, _, _, info = env.step(unit['answer'])
    except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError):
        return 0.0
    return float(info['success'])


if __name__ == '__main__':
    main(score_unit=score_unit)
