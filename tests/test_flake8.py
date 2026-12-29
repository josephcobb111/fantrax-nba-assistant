"""Code quality check running flake8 against the package source."""

from os.path import abspath, dirname, exists
from subprocess import PIPE, Popen

import pytest

import fantrax_nba_assistant

TOP_PATH = abspath(dirname(fantrax_nba_assistant.__file__))


def run_flake8(directory):
    """Run flake8 tests for a directory."""
    args = ["flake8", directory]
    if exists("setup.cfg"):
        args.append(f"--config={abspath('setup.cfg')}")
    proc = Popen(args, stdout=PIPE, stderr=PIPE)
    out, _ = proc.communicate()

    if proc.returncode != 0:
        raise AssertionError("Flake8 issues:\nCalled as : %s\n%s" % (" ".join(args), out.decode("utf-8")))


@pytest.mark.quality
def test_flake8():
    """Execute flake8 test."""
    run_flake8(TOP_PATH)
