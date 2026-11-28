# Tutorial 09: Multi-Agent Workflow and API Integration (TripMind AI)

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Multi-Agent Orchestration, Inter-Agent Communication & REST API Integration  
**Provenance:** Reused and ported from [`rohith154-vsr/TripMind-AI`](https://github.com/rohith154-vsr/TripMind-AI)

---

## 1. Objective

To implement, orchestrate, and deploy a production-grade multi-agent autonomous AI system. Reusing the complete travel planning architecture from the **TripMind-AI** project, this module demonstrates decentralized specialized agents operating under a central coordinator, managing asynchronous task graphs, handling real-time execution state in a database, and serving results over high-performance FastAPI REST endpoints.

---

## 2. Multi-Agent System Architecture

```
                                ┌──────────────────────────┐
                                │   Client Request (REST)  │
                                └─────────────┬────────────┘
                                              │
                                              ▼
                                ┌──────────────────────────┐
                                │ Travel Coordinator Agent │
                                └─────────────┬────────────┘
                                              │
                      ┌───────────────────────┼───────────────────────┐
                      │                       │                       │
                      ▼                       ▼                       ▼
           ┌──────────────────────┐┌──────────────────────┐┌──────────────────────┐
           │ Destination Research ││ Weather Intelligence ││   Local Discovery    │
           │        Agent         ││        Agent         ││        Agent         │
           └──────────┬───────────┘└──────────┬───────────┘└──────────┬───────────┘
                      │                       │                       │
                      └───────────────────────┼───────────────────────┘
                                              │
                                              ▼
                                ┌──────────────────────────┐
                                │ Budget Management Agent  │
                                └─────────────┬────────────┘
                                              │
                                              ▼
                                ┌──────────────────────────┐
                                │ Itinerary Planning Agent │
                                └─────────────┬────────────┘
                                              │
                                              ▼
                                ┌──────────────────────────┐
                                │ Unified Trip Plan JSON   │
                                └──────────────────────────┘
```

### Specialized Agents:
1. **Destination Research Agent (`destination_agent.py`):** Analyzes target geographic locations, historical relevance, cultural context, and geocoding coordinates.
2. **Weather Intelligence Agent (`weather_agent.py`):** Retrieves meteorological forecasts, temperature ranges, seasonal patterns, and packing advisories.
3. **Local Discovery Agent (`local_discovery_agent.py`):** Discovers culinary hotspots, hidden attractions, and neighborhood cultural experiences tailored to traveler style.
4. **Budget Management Agent (`budget_agent.py`):** Performs currency normalization, daily expenditure allocation (accommodation, dining, activities, transit), and cost optimization.
5. **Itinerary Planning Agent (`itinerary_agent.py`):** Synthesizes day-by-day morning, afternoon, and evening timelines with geographic routing efficiency.
6. **Central Travel Coordinator (`coordinator.py`):** Orchestrates task execution pipelines, updates execution status in SQLite/AsyncPG, and guarantees data integrity.

---

## 3. Technology Stack

- **Python 3.10+ / 3.11**
- **FastAPI:** High-performance asynchronous REST API framework
- **SQLAlchemy & aiosqlite / asyncpg:** Async ORM and database state tracking
- **Pydantic v2 & Pydantic-Settings:** Robust schema validation
- **Pytest & Pytest-Asyncio:** Automated async test suite
- **Fallback Knowledge Generator (`fallback_generator.py`):** 65 KB of curated offline domain data guaranteeing 100% test reliability even without external API keys.

---

## 4. Installation & Setup

```bash
cd Tutorial-09-Multi-Agent-API
pip install -r requirements.txt
cp .env.example .env
```

---

## 5. How to Run

### Option A: Launch FastAPI Application Server
```bash
uvicorn main:app --reload --port 8000
```
Open your browser at `http://localhost:8000/docs` to explore interactive Swagger OpenAPI documentation.

### Option B: Execute Automated Test Suite
```bash
pytest tests/ -v
```
All 16 unit and integration tests across agents, APIs, and services execute and pass synchronously.

---

## 6. Core API Endpoints Catalog

| HTTP Method | Route | Description |
|:---|:---|:---|
| `GET` | `/` | Root greeting and documentation link |
| `GET` | `/api/health` | Service health status and active AI provider |
| `GET` | `/api/health/db` | Live database connectivity probe (`SELECT 1`) |
| `POST` | `/api/trips/generate` | Initiates asynchronous multi-agent trip generation |
| `GET` | `/api/trips/{trip_id}` | Retrieves full synthesized trip itinerary and agent trace |
| `GET` | `/api/trips/{trip_id}/status` | Streams real-time agent execution progress |
| `POST` | `/api/agents/run` | Direct invocation endpoint for individual worker agents |

---

## 7. Sample API Request Payload

Stored at [`resources/sample_trip_request.json`](file:///Tutorial-09-Multi-Agent-API/resources/sample_trip_request.json):

```json
{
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
```

---

## 8. Important Academic Observations

- **Decentralized Division of Labor:** Dividing monolithic generation into specialized micro-agents reduces token context clutter and enables targeted error recovery if one agent encounters rate limits.
- **Fail-Safe Offline Generators:** Production agentic systems must incorporate deterministic fallback data layers (`fallback_generator.py`) so enterprise workflows do not crash when upstream foundation APIs experience outages.
