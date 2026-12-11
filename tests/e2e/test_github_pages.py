from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pages_build_stages_slides_and_validates_local_links(tmp_path):
    site = tmp_path / "site"
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_pages.py"), str(site)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (site / "index.html").is_file()
    assert 'href="slides/"' in (site / "index.html").read_text()
    assert (site / "slides" / "index.html").is_file()
    assert (site / "slides" / "graph_bfs.html").is_file()
    assert (site / "slides" / "fonts" / "manrope.woff2").is_file()
