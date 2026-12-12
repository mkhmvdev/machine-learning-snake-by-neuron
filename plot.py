from typing import Iterable, Sequence

import matplotlib.pyplot as plt


def plot_scores(
    scores: Sequence[float],
    mean_scores: Sequence[float],
) -> None:
    """Update one live matplotlib plot after each completed episode."""
    plt.ion()
    plt.clf()
    plt.title("Snake AI Training")
    plt.xlabel("Game")
    plt.ylabel("Score")
    plt.plot(scores, label="Score")
    plt.plot(mean_scores, label="Mean score")
    if scores:
        plt.ylim(ymin=0)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.pause(0.001)
