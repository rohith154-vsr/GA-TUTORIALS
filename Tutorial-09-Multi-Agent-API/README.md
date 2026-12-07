# Tutorial 09: Multi-Agent Workflow and API Integration (TripMind AI)

**Academic Course:** Generative and Agentic AI (GA & AA)
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)
**Module:** Multi-Agent Orchestration, Async Execution & FastAPI REST Integration
**Provenance:** Reused and ported from [`rohith154-vsr/TripMind-AI`](https://github.com/rohith154-vsr/TripMind-AI)

---

## 1. Objective

To implement and verify a production-style multi-agent travel planning backend. Six specialized micro-agents coordinate via an asynchronous task graph (`asyncio.gather` + sequential synthesis), persist execution state in SQLite/AsyncPG via SQLAlchemy async sessions, integrate external Open-Meteo and OpenStreetMap services with curated offline fallbacks, and expose FastAPI REST and SSE endpoints.

---

## 2. Multi-Agent Architecture

1. **Destination Research Agent (`agents/destination_agent.py`):** Geocoding, geographic classification, and curated landmark/cultural research.
2. **Weather Intelligence Agent (`agents/weather_agent.py`):** Open-Meteo 16-day live forecast with seasonal heuristic fallback for distant trip dates.
3. **Local Discovery Agent (`agents/local_discovery_agent.py`):** OpenStreetMap Overpass/Nominatim POI discovery with strict coordinate and zero-fabrication validation.
4. **Budget Management Agent (`agents/budget_agent.py`):** Multi-currency conversion (`INR`, `USD`, `EUR`, `GBP`) and mathematically consistent daily/per-person splits.
5. **Itinerary Planning Agent (`agents/itinerary_agent.py`):** Geographically clustered day-by-day schedule synthesis.
6. **Central Travel Coordinator (`agents/coordinator.py`):** Orchestrates parallel + sequential execution, updates `AgentStatus` in the database, and compiles the unified plan.

![Multi-Agent Architecture](resources/multi_agent_architecture.png)

---

## 3. Technology Stack

- **Python 3.11** (compatible with 3.10–3.12)
- **FastAPI & Uvicorn:** Async REST API and Server-Sent Events (SSE)
- **SQLAlchemy (`aiosqlite` / `asyncpg` / `greenlet`):** Async persistence
- **Pydantic v2 & Pydantic-Settings:** Request validation and `.env` configuration
- **`google-genai` & `openai`:** Optional live LLM synthesis with `services/fallback_generator.py` offline resilience
- **Pytest & Pytest-Asyncio:** **55 automated tests** across `tests/`

---

## 4. Installation & Setup

```bash
cd Tutorial-09-Multi-Agent-API
pip install -r requirements.txt
cp .env.example .env
```

---

## 5. How to Run

### Option A: Launch FastAPI Server
```bash
uvicorn main:app --reload --port 8000
```
Explore interactive OpenAPI docs at `http://localhost:8000/docs`.

### Option B: Run Automated Test Suite (55 tests)
```bash
pytest tests/ -v
```

---

## 6. Verified API Endpoints

| HTTP Method | Route | Description |
|:---|:---|:---|
| `GET` | `/` | Root greeting and docs pointer |
| `GET` | `/api/health` | Service health status and active AI provider |
| `GET` | `/api/health/db` | Live database connectivity probe (`SELECT 1`) |
| `POST` | `/api/trips/generate` | Validates `TripGenerateRequest` and starts background multi-agent orchestration |
| `GET` | `/api/trips` | Lists all saved trips ordered by creation time |
| `GET` | `/api/trips/{trip_id}` | Retrieves full synthesized trip itinerary and metadata |
| `DELETE` | `/api/trips/{trip_id}` | Deletes a trip and its `AgentStatus` records |
| `GET` | `/api/agents/status/{trip_id}` | Polls execution status and provenance metadata for all 6 agents |
| `GET` | `/api/agents/stream/{trip_id}` | Server-Sent Events (SSE) stream of live agent progress |

---

## 7. Sample API Request Payload

Stored at [resources/sample_trip_request.json](resources/sample_trip_request.json):

```json
{
  "preferences": {
    "origin": "Paris",
    "destination": "Rome",
    "departure_date": "2026-09-10",
    "return_date": "2026-09-15",
    "num_travelers": 2,
    "budget": 2000.0,
    "currency": "EUR",
    "travel_style": "Cultural",
    "interests": ["Historical Places", "Food", "Architecture"]
  }
}
```
