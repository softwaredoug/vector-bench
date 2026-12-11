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
    index = (site / "index.html").read_text()
    assert 'href="what-is-a-vector.html"' in index
    assert 'href="https://github.com/softwaredoug/vector-bench"' in index
    assert "Run the code" in index
    assert "Doug Turnbull" in index
    assert "Led Search + ML at Reddit and Shopify" in index
    assert 'href="https://softwaredoug.com"' in index
    assert 'href="https://www.linkedin.com/in/softwaredoug/"' in index
    assert 'href="https://x.com/softwaredoug"' in index
    assert (site / "graph_bfs.html").is_file()
    assert (site / "fonts" / "manrope.woff2").is_file()
    assert (site / "images" / "doug-turnbull.jpg").is_file()
    assert not (site / "slides").exists()
