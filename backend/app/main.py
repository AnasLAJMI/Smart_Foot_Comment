
import logging
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from swagger_ui_bundle import swagger_ui_path

from backend.app.database.connection import create_tables

from backend.app.services.match_service import (
    save_match,
    get_matches,
    get_match_by_id,
    update_match,
    delete_match
)

from backend.app.services.event_service import (
    create_event,
    get_events_by_match
)

from backend.app.schemas.match import MatchCreate
from backend.app.schemas.event import EventCreate


# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# FastAPI application
app = FastAPI(
    title="SmartFoot AI",
    description="Intelligent Football Commentary System",
    version="1.0.0",
    docs_url=None
)
app.openapi_version = "3.0.3"
app.mount(
    "/static",
    StaticFiles(directory=swagger_ui_path),
    name="static"
)


# Database initialization
@app.on_event("startup")
async def startup():
    create_tables()
    logger.info("SmartFoot database initialized")


# =========================
# HOME
# =========================

@app.get("/")
async def home():
    return {
        "project": "SmartFoot AI",
        "message": "Welcome to SmartFoot AI Backend!",
        "status": "running"
    }


# =========================
# HEALTH CHECK
# =========================

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "backend"
    }


@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui():
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>SmartFoot API Docs</title>
        <link rel="stylesheet"
              href="/static/swagger-ui.css">
    </head>
    <body>
        <div id="swagger-ui"></div>
        <script src="/static/swagger-ui-bundle.js"></script>
        <script>
            SwaggerUIBundle({{
                url: "/openapi.json",
                dom_id: "#swagger-ui"
            }});
        </script>
    </body>
    </html>
    """
    return HTMLResponse(html)


# =========================
# MATCH MANAGEMENT
# =========================

@app.post("/matches", status_code=201)
async def create_match_endpoint(match: MatchCreate):

    new_match = save_match(match)

    return {
        "message": "Match created successfully",
        "match": new_match
    }


@app.get("/matches")
async def list_matches():

    matches = get_matches()

    return {
        "total": len(matches),
        "matches": matches
    }


@app.get("/matches/{match_id}")
async def get_match(match_id: int):

    match = get_match_by_id(match_id)

    if match is None:
        raise HTTPException(
            status_code=404,
            detail="Match not found"
        )

    return {"match": match}


@app.put("/matches/{match_id}")
async def update_match_endpoint(
    match_id: int,
    match: MatchCreate
):

    updated_match = update_match(match_id, match)

    if updated_match is None:
        raise HTTPException(
            status_code=404,
            detail="Match not found"
        )

    return {
        "message": "Match updated successfully",
        "match": updated_match
    }


@app.delete("/matches/{match_id}")
async def delete_match_endpoint(match_id: int):

    deleted = delete_match(match_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Match not found"
        )

    return {
        "message": "Match deleted successfully",
        "match_id": match_id
    }


# =========================
# EVENT MANAGEMENT
# =========================

@app.post("/matches/{match_id}/events", status_code=201)
async def create_event_endpoint(
    match_id: int,
    event: EventCreate
):

    # Check match ID
    if event.match_id != match_id:
        raise HTTPException(
            status_code=400,
            detail="Match ID mismatch"
        )

    # Check if match exists
    match = get_match_by_id(match_id)

    if match is None:
        raise HTTPException(
            status_code=404,
            detail="Match not found"
        )

    new_event = create_event(event)

    return {
        "message": "Event created successfully",
        "event": new_event
    }


@app.get("/matches/{match_id}/events")
async def list_match_events(match_id: int):

    match = get_match_by_id(match_id)

    if match is None:
        raise HTTPException(
            status_code=404,
            detail="Match not found"
        )

    events = get_events_by_match(match_id)

    return {
        "match_id": match_id,
        "total_events": len(events),
        "events": events
    }


# =========================
# AI COMMENTARY
# =========================

@app.post("/matches/{match_id}/commentary")
async def generate_commentary_for_match(
    match_id: int,
    language: Literal["ar", "fr"] = Query(default="ar")
):

    # 1. Check if match exists
    match = get_match_by_id(match_id)

    if match is None:
        raise HTTPException(
            status_code=404,
            detail="Match not found"
        )

    # 2. Get match events
    events = get_events_by_match(match_id)

    if not events:
        return {
            "match_id": match_id,
            "message": "No events found for this match",
            "commentary": None
        }

    # 3. Select the latest event
    latest_event = max(
        events,
        key=lambda event: (
            event["minute"],
            event.get("id", 0)
        )
    )

    # 4. Generate AI commentary
    try:
        from ai_engine.commentary.commentary_engine import (
            generate_match_commentary
        )

        commentary = generate_match_commentary(
            latest_event,
            language
        )

        if not commentary:
            raise RuntimeError("Empty commentary response")

    except (ValueError, ImportError) as error:
        logger.error("AI configuration error: %s", error)

        raise HTTPException(
            status_code=503,
            detail="AI commentary service is not configured correctly"
        )

    except Exception:
        logger.exception("Commentary generation failed")

        raise HTTPException(
            status_code=502,
            detail="AI commentary generation failed"
        )

    # 5. Return result
    return {
        "match_id": match_id,
        "match": match,
        "event": latest_event,
        "language": language,
        "commentary": commentary
    }
