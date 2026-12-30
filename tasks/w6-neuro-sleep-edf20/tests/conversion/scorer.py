"""Score pooled epoch accuracy as specified by LGFNet Eq. 18."""

from rawbench_scorer import main


def score_epoch(unit):
    return float(unit["answer"] == unit["key"])


if __name__ == "__main__":
    main(score_unit=score_epoch)
