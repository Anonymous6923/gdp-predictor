"""Run the FastAPI server.

Usage:
    python run.py                # serve on http://127.0.0.1:8000
    python run.py --ingest       # seed + ingest World Bank data first, then serve
"""

from __future__ import annotations

import argparse

import uvicorn

from app.database import Base, SessionLocal, engine
from app.ingestion import ingest_all, seed_reference_data


def main() -> None:
    parser = argparse.ArgumentParser(description="GDP Predictor server")
    parser.add_argument("--ingest", action="store_true", help="seed + ingest before serving")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    # Dev convenience: create tables if they do not exist.
    Base.metadata.create_all(bind=engine)

    if args.ingest:
        db = SessionLocal()
        try:
            seed_reference_data(db)
            print("Ingesting World Bank data (this may take a moment)...")
            results = ingest_all(db)
            print("Ingested rows per country:", results)
        finally:
            db.close()

    uvicorn.run("app.api.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()