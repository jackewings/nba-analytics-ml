from __future__ import annotations

import sys
from pathlib import Path


def ensure_src_on_path() -> None:
    """Ensure `src/` is importable.

    This repo uses a `src/` layout. In some environments (notably on macOS),
    editable install `.pth` files can be ignored if they are marked hidden,
    which breaks imports like `import nba_analytics_ml` when running entrypoints.

    Keeping this as a tiny, repo-root module lets scripts/services/apps call it
    before importing from the package.
    """

    repo_root = Path(__file__).resolve().parent
    src_dir = repo_root / "src"
    src_str = str(src_dir)

    if src_dir.exists() and src_str not in sys.path:
        sys.path.insert(0, src_str)
