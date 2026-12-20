"""``python -m saqr`` entry point; delegates to :func:`saqr.cli.main`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
