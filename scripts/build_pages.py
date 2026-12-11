from __future__ import annotations

import argparse
from html.parser import HTMLParser
import re
import shutil
from pathlib import Path
from urllib.parse import unquote, urlsplit


REPO_ROOT = Path(__file__).resolve().parents[1]
SLIDES_SOURCE = REPO_ROOT / "slides"
ROOT_INDEX = REPO_ROOT / "index.html"
CSS_URL = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.IGNORECASE)


class LocalLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name in {"href", "src"} and value:
                self.links.append(value)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)


def local_target(source: Path, value: str, site_root: Path) -> Path | None:
    url = urlsplit(value)
    if url.scheme or url.netloc or not url.path:
        return None
    if url.path.startswith("/"):
        raise ValueError(f"root-relative URL is not project-pages safe: {value}")

    target = (source.parent / unquote(url.path)).resolve()
    if not target.is_relative_to(site_root.resolve()):
        raise ValueError(f"URL escapes the published site: {value}")
    if url.path.endswith("/") or target.is_dir():
        target /= "index.html"
    return target


def check_local_links(site_root: Path) -> None:
    errors: list[str] = []
    sources = [*site_root.rglob("*.html"), *site_root.rglob("*.css")]
    for source in sources:
        if source.suffix == ".html":
            parser = LocalLinks()
            parser.feed(source.read_text(encoding="utf-8"))
            links = parser.links
        else:
            links = [match.group(2).strip() for match in CSS_URL.finditer(source.read_text(encoding="utf-8"))]

        for link in links:
            try:
                target = local_target(source, link, site_root)
            except ValueError as error:
                errors.append(f"{source.relative_to(site_root)}: {error}")
                continue
            if target is not None and not target.is_file():
                errors.append(f"{source.relative_to(site_root)}: missing local target {link}")

    if errors:
        raise SystemExit("Broken links in the Pages site:\n" + "\n".join(errors))


def build(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT_INDEX, output / "index.html")
    shutil.copytree(SLIDES_SOURCE, output / "slides", dirs_exist_ok=True)
    check_local_links(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage and validate the static GitHub Pages site.")
    parser.add_argument("output", type=Path, help="empty directory to write the Pages site into")
    args = parser.parse_args()
    build(args.output.resolve())


if __name__ == "__main__":
    main()
