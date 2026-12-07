"""Module entrypoint for `python -m dubbing_video`."""

import sys

from dubbing_video.cli import main

if __name__ == "__main__":
    sys.exit(main())
