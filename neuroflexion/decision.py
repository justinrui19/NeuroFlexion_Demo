"""Turn a stream of grasp scores into a stable open / closed state."""

from __future__ import annotations


class TwoVote:
    """
    Two scores in a row at or above `tau` close the hand. Two in a row at or
    below 1 - tau open it again. Anything in between clears the count, so the
    glove does not flicker when the score hovers around one value.
    """

    def __init__(self, tau: float = 0.65, votes: int = 2):
        self.tau, self.votes = tau, votes
        self.state = "rest"
        self.run = 0
        self._last: str | None = None

    def vote(self, p: float) -> str | None:
        return "flex" if p >= self.tau else "rest" if p <= 1 - self.tau else None

    def update(self, p: float) -> str | None:
        """Register one score. Returns the new state when it changes, otherwise None."""
        v = self.vote(p)
        if v is None:
            self.clear()
            return None
        self.run = min(self.run + 1, self.votes) if v == self._last else 1
        self._last = v
        if self.run >= self.votes and v != self.state:
            self.state = v
            return v
        return None

    def clear(self):
        """Break the current run without changing the state (rejected window)."""
        self.run, self._last = 0, None

    def reset(self):
        self.clear()
        self.state = "rest"


def adjust_prior(p: float, trained: float, deployed: float) -> float:
    """
    Shift a score from the training share of grasps to another one, by multiplying
    the odds by the ratio of priors (Saerens et al., 2002).

    `deployed` sets how readily the hand closes at a fixed threshold. It is chosen
    on held-out trials (training/operating.py), not set to the true rate of grasps,
    so an adjusted 0.65 is an operating point and not a 65 % probability.
    """
    a = p * deployed / trained
    b = (1 - p) * (1 - deployed) / (1 - trained)
    return a / (a + b)
