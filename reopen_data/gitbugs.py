"""Load the GitBugs snapshot CSVs and pick which issues to fetch."""
from __future__ import annotations

import pandas as pd

from .config import Project

DEFAULT_RESOLUTIONS = {"Fixed", "completed"}
# Issues that were reopened when GitBugs took its snapshot (Jira Status=Reopened,
# VS Code Resolution=reopened). Many were fixed again later and are likely positives.
REOPENED_MARKERS = {"Reopened", "reopened"}


def load(project: Project) -> pd.DataFrame:
    df = pd.read_csv(project.csv_path, dtype={"Issue id": str})
    df["Issue id"] = df["Issue id"].str.strip()
    return df


def select_ids(project: Project, sample: int | None = None, seed: int = 0, ids: list[str] | None = None,
               resolutions: set[str] | None = DEFAULT_RESOLUTIONS, limit: int | None = None) -> list[str]:
    """Issue ids to fetch. `ids` wins over everything else; `resolutions=None` keeps all rows."""
    if ids:
        return [str(i) for i in ids]
    df = load(project)
    if resolutions:
        keep = df["Resolution"].isin(resolutions | REOPENED_MARKERS)
        if "Status" in df:
            keep |= df["Status"].isin(REOPENED_MARKERS)
        df = df[keep]
    if sample is not None and sample < len(df):
        df = df.sample(n=sample, random_state=seed)
    out = df["Issue id"].tolist()
    return out[:limit] if limit else out
