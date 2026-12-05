"""Keep the website's local assets and example command in sync."""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

SITE_DIR = Path(__file__).resolve().parents[1] / "docs"


class LocalAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name not in ("href", "src") or not value:
                continue
            url = urlparse(value)
            if not url.scheme and not url.netloc and url.path:
                self.paths.append(url.path)


def test_local_website_assets_exist():
    parser = LocalAssets()
    parser.feed((SITE_DIR / "index.html").read_text())
    assert parser.paths
    assert all((SITE_DIR / path).is_file() for path in parser.paths)


def test_website_demo_uses_current_package_command():
    html = (SITE_DIR / "index.html").read_text()
    command = "PYTHONPATH=src python3 -m retrieve"
    assert html.count(command) == 2  # static fallback and animated demo
    assert "trieve.py" not in html
