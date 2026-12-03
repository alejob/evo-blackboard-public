"""Operational checkpoint settings, separate from the frozen scientific condition."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CheckpointConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal["durable_v1"] = "durable_v1"
    # None is an explicit opt-in for runs authorized without a wall-time bound.
    wall_time_seconds: int | None = Field(default=172800, strict=True, ge=1)
    safety_margin_seconds: int = Field(default=1800, strict=True, ge=0)

    @model_validator(mode="after")
    def valid_margin(self) -> "CheckpointConfig":
        if self.wall_time_seconds is not None and self.safety_margin_seconds >= self.wall_time_seconds:
            raise ValueError("checkpoint safety margin must be smaller than the allocation")
        return self
