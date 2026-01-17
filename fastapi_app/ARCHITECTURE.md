# Vetted.ai Client Matching System Architecture

## Overview

The Vetted.ai matching system uses a **4-Stage AI Pipeline** to match Client Projects with Vetted Candidates. It combines **Autonomous SQL Agents**, **Vector Search**, and a **Multi-Agent Reasoning Debate** to ensure the highest quality matches.

---

## 🏗️ The 4-Stage Pipeline

### Stage 1: The Recruiter (Custom SQL Agent)
**Goal**: Identify a pool of qualified candidates based on hard skill filters.
- **Logic**: Autonomous ReAct Agent (`matching/custom_sql_agent.py`) that iteratively queries Supabase.
- **Self-Correction**: Automatically relaxes filters if initial results are limited (Prioritizes Recall).

### Stage 2: The Researcher (Vector Search)
**Goal**: Rank candidates based on semantic compatibility of their portfolios/evidence.
- **Logic**: Vector Search (`matching/vector_search.py`) comparing project description against Qdrant collections.
- **Data**: Searches across Reports, Blueprints, Evidence, and Repository Docs.

### Stage 3: The Analyst (Synthesis Agent)
**Goal**: Generate a detailed "Fit-and-Gap" analysis for each candidate.
- **Logic**: LLM-powered synthesis (`matching/synthesis_agent.py`) that generates a `CompatibilityBrief`.
- **Output**: Selection rationale, technical alignment, and potential challenges.

### Stage 4: The Board (Reasoning Agent)
**Goal**: Final technical validation through multi-agent debate.
- **Logic**: LangGraph-based debate (`matching/reasoning_agent.py`).
- **Agents**: 
    - **Advocate**: Argues for the candidate's strengths.
    - **Critic**: Highlights technical risks and gaps.
    - **Judge**: Provides the final suitability score and verdict.

---

## 🔄 Data Flow Diagram

```mermaid
graph TD
    %% Entry Point
    UI["Client Hiring Portal"] -->|Post Project| API["/api/client/match (FastAPI)"]
    
    subgraph "Stage 1: SQL Retrieval"
        API --> SQL_AGENT[Custom SQL Agent]
        SQL_AGENT <-->|Iterative Search| SUPA[(Supabase DB)]
        SQL_AGENT --> SQL_POOL[Candidate Pool]
    end
    
    subgraph "Stage 2: Semantic Re-ranking"
        SQL_POOL --> VEC_SEARCH[Vector Search]
        VEC_SEARCH <-->|Similarity Match| QDRANT[(Qdrant DB)]
        VEC_SEARCH --> HYBRID_POOL[Ranked Pool]
    end
    
    subgraph "Stage 3 & 4: Synthesis & Reasoning"
        HYBRID_POOL --> SYN_AGENT[Synthesis Agent]
        SYN_AGENT -->|Fit Analysis| REASON_AGENT[Reasoning Agent]
        subgraph "Debate Loop (LangGraph)"
            ADV[Advocate] <-->|Debate| CRIT[Critic]
            CRIT -->|Verdict| JUDGE[Judge]
        end
        REASON_AGENT -->|Final Decision| RESULT[Suitability Score]
    end
    
    %% Final Output
    RESULT -->|Ranked Matches| UI
    EXT_LOGS[System Trace] -.->|Debug Logs| UI
```

---

## 📂 Key Files & Structure

```
fastapi_app/
├── api/
│   ├── client_routes.py       # Orchestrates the 4-stage pipeline
│   └── ...
├── matching/
│   ├── custom_sql_agent.py    # Stage 1: Autonomous SQL Agent
│   ├── vector_search.py       # Stage 2: Semantic Search Engine
│   ├── synthesis_agent.py     # Stage 3: Fit-and-Gap Analysis
│   ├── reasoning_agent.py     # Stage 4: Multi-Agent Debate Logic
│   └── models.py              # Shared Pydantic data models
└── database/
    ├── supabase_client.py     # Supabase DB Wrapper
    └── qdrant_client.py       # Vector DB Wrapper
```
