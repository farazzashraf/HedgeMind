# Vetted.ai Client Matching System Architecture

## Overview

The Vetted.ai matching system uses a **2-Stage AI Pipeline** to match Client Projects with Vetted Candidates. It moves beyond simple keyword matching by combining **Autonomous SQL Agents** (Logic/Filtering) with **Vector Search** (Semantic/Contextual Understanding).

---

## 🏗️ The 2-Stage Pipeline

### Stage 1: The Recruiter (Custom SQL Agent)

**Goal**: Identify a "pool" of qualified candidates who meet the hard skills skills requirements.

- **Logic**:
  - Autonomous ReAct Agent (`matching/custom_sql_agent.py`)
  - Iteratively queries the `Supabase` database to find people with the right `tech_stack` and `domains`.
  - **Self-Correction**: If it finds too few candidates, it relaxes the filters (e.g., dropping "Fintech" requirement) to prioritize **Recall**.
- **Output**: A list of ~10-20 potential candidates + Extracted Requirements.

### Stage 2: The Analyst (Vector Search)

**Goal**: Rank the candidates by who has the most relevant actual experience.

- **Logic**:
  - Vector Engine (`matching/vector_search.py`)
  - Embeds the full project description using **Google Embeddings API**.
  - Searches **Qdrant Vector DB** for deep semantic matches in candidate reports, blueprints, and code evidence.
- **Output**: The single best match with a semantic similarity score.

---

## 📂 Key Files & Structure

```
fastapi_app/
├── api/
│   ├── client_routes.py       # (Controller) Orchestrates the full pipeline
│   ├── google_embedder_client.py # (Driver) Google AI Embeddings wrapper
│   └── ...
├── matching/
│   ├── custom_sql_agent.py    # (Core) Autonomous Agent for Stage 1
│   ├── vector_search.py       # (Core) Semantic Search Engine for Stage 2
│   └── models.py              # (Data) Shared data structures (CandidateMatch)
├── database/
│   └── supabase_client.py     # (Tool) Database interaction layer
├── test_pipeline_final.py     # (Verification) End-to-end test script
└── main.py                    # (Entry) FastAPI Application
```

## 🔄 Data Flow Diagram

```mermaid
graph TD
    User((User)) -->|POST /api/client/match| Router[api/client_routes.py]

    subgraph "Stage 1: Broad Filtering"
        Router -->|1. Project Description| SQLAgent[matching/custom_sql_agent.py]
        SQLAgent <-->|Loop: Search & Refine| DB[(Supabase DB)]
        SQLAgent -->|2. Candidates & Criteria| Router
    end

    subgraph "Stage 2: Deep Ranking"
        Router -->|3. Candidates + Description| Vector[matching/vector_search.py]
        Vector -->|Embed| Google[Google Models]
        Vector <-->|Semantic Match| VectorDB[(Qdrant DB)]
        Vector -->|4. Ranked Matches| Router
    end

    Router -->|5. Final Response| User
```
