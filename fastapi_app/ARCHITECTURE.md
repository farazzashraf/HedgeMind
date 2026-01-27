# Vetted.ai FastAPI Application Architecture

## Overview

The Vetted.ai FastAPI application is a dual-purpose system designed to:
1.  **Assess Candidates**: Transform raw GitHub repositories into structured professional profiles using a multi-agent LangGraph workflow.
2.  **Match Projects**: Connect client project requirements with the best-vetted candidates using an agentic 4-stage matching pipeline.

---

## 🏗️ The Candidate Assessment Pipeline (LangGraph)

**Goal**: Analyze 1-5 GitHub repositories to generate a comprehensive "Candidate Profile."

### Workflow Stages
- **Stage 1: Ingestion**: Clones repositories and indexes documents into memory and Qdrant.
- **Stage 2: Architect**: Analyzes project structure, technology stacks, and complexity.
- **Stage 3: Detective**: Generates technical assessment questions based on the codebase.
- **Stage 4: Analyst**: Scans code for evidence and answers to the generated questions.
- **Stage 5: Reporter**: Compiles findings into a detailed project report.
- **Stage 6: Biographer**: Synthesizes a professional narrative for the candidate.
- **Stage 7: Encoder**: Extracts structured skill data and persists results to Supabase and Qdrant.

---

## 🏗️ The Client Matching Pipeline

**Goal**: Identify and rank the top-5 candidates for a specific project description.

### Stage 1: The Recruiter (Custom SQL Agent)
- **Logic**: Autonomous ReAct Agent (`matching/custom_sql_agent.py`) that queries Supabase for hard-skill matches.
- **Self-Correction**: Automatically relaxes filters if initial results are limited to maximize recall.

### Stage 2: The Researcher (Vector Search)
- **Logic**: Semantic re-ranking (`matching/vector_search.py`) using Qdrant.
- **Data**: Compares project requirements against Candidate reports, blueprints, and skills.

### Stage 3: The Board (Reasoning Agent)
- **Logic**: Multi-agent debate (`matching/reasoning_agent.py`) using LangGraph (Advocate/Critic/Judge) to validate technical suitability.

### Stage 4: The Analyst (Synthesis Agent)
- **Logic**: Generates final "Fit-and-Gap" analysis briefs for the top selected candidates.

---

## 🔄 System Data Flow

```mermaid
graph TD
    %% Assessment Flow
    GH[GitHub Repos] -->|Ingest| AGENT_PIPE[Assessment Pipeline]
    AGENT_PIPE -->|Vectors| QDRANT[(Qdrant DB)]
    AGENT_PIPE -->|Structured| SUPA[(Supabase DB)]
    
    %% Matching Flow
    UI[Client Request] -->|Match| MATCH_PIPE[Matching Pipeline]
    MATCH_PIPE <-->|Filter| SUPA
    MATCH_PIPE <-->|Semantic Rank| QDRANT
    MATCH_PIPE -->|Debate & Synthesis| FINAL[Top 5 Matches]
```

---

## 📂 Key Files & Structure

```
fastapi_app/
├── main.py                 # Orchestrator for Assessment Pipeline
├── langgraph_agents.py     # Agent node definitions for Assessment
├── client_routes.py        # Orchestrator for Matching Pipeline
├── matching/               # Matching Pipeline Logic
│   ├── custom_sql_agent.py    # SQL Retrieval
│   ├── vector_search.py       # Semantic Re-ranking
│   ├── reasoning_agent.py     # Multi-agent Debate
│   └── synthesis_agent.py     # Brief Generation
├── api/                    # Shared API components and utilities
│   ├── data_pipeline.py       # Git Ingestion & Embedding
│   └── config.py              # Provider & Model Configuration
└── database/               # DB Client Wrappers (Supabase, Qdrant)
```
