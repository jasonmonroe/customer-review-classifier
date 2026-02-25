# src/utils.py

import time
import random
from pathlib import Path
from src.config import *

# ==================================
#  HELPER FUNCTIONS
# ==================================

# --- Functions --- #
def get_run_id() -> str:
    """ Generates a unique ID for the current run. """
    return 'RUN ID: ' + str(random.randint(10000, 99999))


def start_timer() -> float:
    """
    Start a timer
    """
    return time.time()


def get_time(start_time_float: float) -> str:
    diff = abs(time.time() - start_time_float)
    _, remainder = divmod(diff, SECS_IN_MIN*SECS_IN_MIN)
    minutes, seconds = divmod(remainder, SECS_IN_MIN)
    fractional_seconds = seconds - int(seconds)

    ms = fractional_seconds * MSEC
    return f"{int(minutes)}m {int(seconds)}s {int(ms)}ms"


def show_timer(start_time_int: float) -> None:
    print(f"Run Time: {get_time(start_time_int)}")


def show_banner(title: str, section: str = '') -> None:
    """Prints a stylized banner for console readability."""
    padding = 2
    strlen = len(title) + padding
    line = '+-' + '-' * strlen + '-+'

    print('')
    print(line)
    print('|  ' + title.upper() + '  |')
    print(line)

    if section:
        print('| ' + section)

    print('')

# --- Filesystem helpers --- #

def ensure_dir(dirpath: str | Path) -> Path:
    """Ensure the directory exists and return it as a Path.

    If a file path is passed (path has a suffix like '.csv'), its parent directory
    will be created and returned.
    """
    p = Path(dirpath)
    # If path looks like a file (has a suffix), use its parent directory
    if p.suffix:
        p = p.parent
    p.mkdir(parents=True, exist_ok=True)
    return p

# --- Plot helpers (kept minimal) --- #

def save_figure(fig, out_path: str | Path) -> None:
    # import matplotlib lazily so utils doesn't require heavy deps on import
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)

