"""Load the bundled templates for offline reports."""

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined


def page_templates(page: str) -> Environment:
    root = Path(__file__).parent
    return Environment(
        loader=FileSystemLoader(root / page),
        autoescape=True,
        undefined=StrictUndefined,
    )
