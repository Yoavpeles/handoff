import threading
from contextlib import contextmanager

import mujoco.viewer


@contextmanager
def open_viewer(model, data):
    """Show the sim in a window for as long as the with block runs."""
    before = set(threading.enumerate())
    with mujoco.viewer.launch_passive(model, data) as viewer:
        threads = set(threading.enumerate()) - before
        yield viewer
    # Python crashes on exit if the window's thread is still closing.
    for thread in threads:
        thread.join(timeout=5)
