"""Allow ``python3 -m release_diag``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
