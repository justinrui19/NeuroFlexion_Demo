"""NeuroFlexion: imagine closing your hand, and the glove closes it."""

from pathlib import Path

FS = 256                       # EPOC X sampling rate, Hz
CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
N_CH = len(CHANNELS)

WIN = 3 * FS                   # decision window: 768 samples per channel
CTX = 5 * FS                   # filtered context: the first 2 s are discarded
HOP = FS // 2                  # one decision every 0.5 s

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WEIGHTS = Path(__file__).resolve().parent / "weights"


def ch(name: str) -> int:
    """Index of a channel by its 10-20 label."""
    return CHANNELS.index(name)
