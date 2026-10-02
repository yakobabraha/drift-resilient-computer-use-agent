"""Backward-compatible wrapper for the canonical ``resilient-cua`` command."""

from resilient_cua.general_cli import main


if __name__ == "__main__":
    raise SystemExit(main())
