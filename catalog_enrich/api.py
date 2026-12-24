"""Optional FastAPI service: POST /enrich with one raw supplier record."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from .data import generate
from .pipeline import enrich_record
from .taxonomy import TaxonomyClassifier, clean_text


class SupplierRecord(BaseModel):
    sku: str
    supplier: str = "unknown"
    title: str
    description: str = ""
    attr_color: str = ""
    attr_size: str = ""
    attr_material: str = ""
    attr_capacity_gb: str = ""
    attr_volume_ml: str = ""
    attr_wattage_w: str = ""
    attr_pack_count: str = ""
    attr_dimensions_cm: str = ""
    attr_weight_kg: str = ""


def create_app(n_train: int = 1500, seed: int = 7) -> FastAPI:
    g = generate(n_train, seed)
    clf = TaxonomyClassifier().fit(
        [clean_text(t, d) for t, d in zip(g.feed["title"], g.feed["description"])], list(g.truth["leaf"]))
    app = FastAPI(title="Kestrel Lane catalog enrichment (demo)")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/enrich")
    def enrich(rec: SupplierRecord):
        return enrich_record(rec.model_dump(), clf)

    return app
