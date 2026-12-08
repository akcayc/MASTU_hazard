"""Print to the screen and to a report file at once.

    with tee.report("hazard_EPM_report.txt"):
        ...                      # every print lands in both

The file's first line is the command that produced it.  Only stdout is
copied; tracebacks and warnings still go to the screen alone.
"""
import contextlib
import shlex
import sys


class _Both:
    def __init__(self, screen, fh):
        self.screen, self.fh = screen, fh

    def write(self, s):
        self.screen.write(s)
        self.fh.write(s)
        return len(s)

    def flush(self):
        self.screen.flush()
        self.fh.flush()

    def __getattr__(self, name):          # isatty, encoding, ... from the screen
        return getattr(self.screen, name)


@contextlib.contextmanager
def report(path):
    with open(path, "w") as fh:
        fh.write("command: " + " ".join(shlex.quote(a) for a in sys.argv) + "\n\n")
        old = sys.stdout
        sys.stdout = _Both(old, fh)
        try:
            yield path
        finally:
            sys.stdout = old
