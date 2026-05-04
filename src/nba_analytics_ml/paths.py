from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RepoPaths:
    root: Path

    @staticmethod
    def detect(start: str | Path | None = None) -> "RepoPaths":
        here = Path(start or Path.cwd()).resolve()
        for candidate in [here, *here.parents]:
            if (candidate / "pyproject.toml").exists():
                return RepoPaths(root=candidate)
        return RepoPaths(root=here)

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def modeling_dir(self) -> Path:
        return self.processed_dir / "modeling"

    @property
    def schedule_cache_dir(self) -> Path:
        return self.processed_dir / "app" / "schedule"
