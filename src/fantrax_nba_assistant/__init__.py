"""Package initialization."""

from fantrax_nba_assistant._git_version import get_versions  # noqa
from fantrax_nba_assistant._version import __version__  # noqa

__git_version__ = get_versions()["version"]
del get_versions
