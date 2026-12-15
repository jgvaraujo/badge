"""Workspace-level application settings persisted as JSON."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from badge.data.schema import BandingStrategy
from badge.modeling.spec import FamilyType, LinkType

SignificanceCriterion = Literal["pvalue", "se_pct", "combined"]


class AppSettings(BaseModel):
    """General Badge application settings stored in workspace_settings.json."""

    # Significance highlighting
    significance_criterion: SignificanceCriterion = "pvalue"
    p_insignificant: float = Field(default=0.10, ge=0.0, le=1.0)
    p_borderline: float = Field(default=0.05, ge=0.0, le=1.0)
    se_pct_high: float = Field(default=50.0, ge=0.0)
    se_pct_medium: float = Field(default=25.0, ge=0.0)

    # Modeling defaults
    default_family: FamilyType = "poisson"
    default_link: LinkType = "auto"
    default_standardize_numeric: bool = True
    default_robust_se: bool = False
    default_alpha: float = Field(default=0.0, ge=0.0)

    # One-Way defaults
    default_banding_strategy: BandingStrategy = "exposure_quantile"
    default_n_bins: int = Field(default=10, ge=2, le=50)
    confidence_level: float = Field(default=0.95)
    show_one_way_table: bool = True
    show_beta_table: bool = True

    # Sample dataset
    sample_n_rows: int = Field(default=15_000, ge=500, le=200_000)

    # Notifications
    notification_toast_seconds: int = Field(default=5, ge=1, le=60)

    def confidence_z(self) -> float:
        """Two-sided normal quantile for the configured confidence level."""
        from scipy import stats

        alpha = 1.0 - float(self.confidence_level)
        return float(stats.norm.ppf(1.0 - alpha / 2.0))


class SettingsStore:
    """Load and save AppSettings for a workspace root."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "workspace_settings.json"
        self.root.mkdir(parents=True, exist_ok=True)

    def load(self) -> AppSettings:
        if not self.path.exists():
            return AppSettings()
        return AppSettings.model_validate_json(self.path.read_text(encoding="utf-8"))

    def save(self, settings: AppSettings) -> AppSettings:
        self.path.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
        return settings
