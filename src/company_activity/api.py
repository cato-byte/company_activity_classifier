"""The API. /docs describes it, and lets you try it."""

import os
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .bundle import Bundle
from .sectors import SECTORS

Name = Annotated[str, Field(min_length=1, max_length=200)]


class Names(BaseModel):
    names: list[Name] = Field(min_length=1, max_length=1000)


class Suggestion(BaseModel):
    name: str
    sector: str | None = Field(description="Letter of the NACE section, or null: not sure")
    label: str | None
    confidence: float


def create_app(bundle):
    app = FastAPI(title="Company activity classifier")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model")
    def describe_model() -> dict:
        """Say what the model learned from, and how good it is."""
        return bundle.description

    @app.post("/classify")
    def classify(body: Names) -> list[Suggestion]:
        """Suggest the sector of each company."""
        return [
            Suggestion(name=name, sector=sector, label=SECTORS.get(sector), confidence=confidence)
            for name, (sector, confidence) in zip(
                body.names, bundle.classify(body.names), strict=True
            )
        ]

    return app


def start():
    """Open the model of the folder MODEL_FOLDER. Used by the Docker image."""
    return create_app(Bundle.load(os.environ.get("MODEL_FOLDER", "model")))
