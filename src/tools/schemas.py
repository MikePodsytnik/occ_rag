"""Wire schemas for planner actions. Dispatch and runtime theme checks belong to T08."""

import unicodedata
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from src.config import MAX_QUERY_CHARS
from src.retrieval.query_cleaning import WhitespaceQueryCleaner


def author_key(name: str) -> str:
    return WhitespaceQueryCleaner().clean(unicodedata.normalize("NFKC", name).casefold())


class StrictObject(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class FiltersSchema(StrictObject):
    theme: str | None = Field(default=None, min_length=1, max_length=256)
    year_from: int | None = Field(default=None, ge=1, le=9999)
    year_to: int | None = Field(default=None, ge=1, le=9999)
    author: str | None = Field(default=None, min_length=1, max_length=256)

    @field_validator("theme", mode="before")
    @classmethod
    def normalize_text(cls, value: object) -> object:
        return WhitespaceQueryCleaner().clean(value) if isinstance(value, str) else value

    @field_validator("author", mode="before")
    @classmethod
    def normalize_author(cls, value: object) -> object:
        return author_key(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def years_are_ordered(self) -> "FiltersSchema":
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("year_from must be at most year_to")
        return self


class HybridArguments(StrictObject):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    top_k: int = Field(ge=1, le=10)
    filters: FiltersSchema = Field(default_factory=FiltersSchema)

    @field_validator("query", mode="before")
    @classmethod
    def normalize_query(cls, value: object) -> object:
        return WhitespaceQueryCleaner().clean(value) if isinstance(value, str) else value


class MetadataArguments(StrictObject):
    filters: FiltersSchema = Field(default_factory=FiltersSchema)
    limit: int = Field(ge=1, le=100)


class StatisticsArguments(StrictObject):
    group_by: Literal["year", "theme"]
    filters: FiltersSchema = Field(default_factory=FiltersSchema)


class HybridAction(StrictObject):
    action: Literal["hybrid_search"]
    arguments: HybridArguments


class MetadataAction(StrictObject):
    action: Literal["search_metadata"]
    arguments: MetadataArguments


class StatisticsAction(StrictObject):
    action: Literal["get_statistics"]
    arguments: StatisticsArguments


class FinishAction(StrictObject):
    action: Literal["finish"]
    arguments: StrictObject


ACTION_SCHEMA = TypeAdapter(Annotated[
    HybridAction | MetadataAction | StatisticsAction | FinishAction,
    Field(discriminator="action"),
])
