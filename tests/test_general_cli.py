from __future__ import annotations

from urllib.parse import parse_qs, urlsplit

import pytest

from resilient_cua.general_cli import (
    DEFAULT_INSTRUCTION,
    build_parser,
    main,
    page_with_drift,
)


def test_cli_defaults_to_the_general_pipeline_example() -> None:
    args = build_parser().parse_args([])

    assert args.instruction == DEFAULT_INSTRUCTION
    assert args.episodes == 1
    assert args.page is None
    assert args.threshold == 0.72
    assert args.max_steps == 30


def test_cli_encodes_controlled_page_drift(tmp_path) -> None:
    page = tmp_path / "example.html"
    page.write_text("<html></html>", encoding="utf-8")

    result = urlsplit(page_with_drift(page, "relocation,style", 2))

    assert result.scheme == "file"
    assert parse_qs(result.query) == {
        "drift": ["relocation,style"],
        "intensity": ["2"],
    }


def test_cli_help_does_not_require_optional_browser_dependencies(capsys) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--help"])

    assert raised.value.code == 0
    output = capsys.readouterr().out
    assert "general hierarchical hybrid CUA" in output
    assert "--page" in output
    assert "--pip-mode" not in output
    assert "--drift" in output
