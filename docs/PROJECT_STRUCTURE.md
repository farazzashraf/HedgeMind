# Project Structure Documentation

Complete guide to the AI Vetting Platform codebase organization and file purposes.

## Directory Layout

```
vetted-ai/
│
├── 📄 ROOT CONFIGURATION FILES
│   ├── app_langgraph.py              # Streamlit frontend UI (796 lines)
│   ├── langgraph_agents.py           # LangGraph backend orchestration (916 lines)
│   ├── requirements.txt               # Python package dependencies
│   ├── .env.example                   # Environment variables template
│   ├── .gitignore                     # Git ignore rules
│   ├── Dockerfile                     # Docker containerization
│   ├── pyproject.toml                 # Project configuration
│   └── README.md                      # Main project documentation
│
├── 📁 api/ - BACKEND API LAYER
│   │
│   ├── 📄 CORE FILES
│   │   ├── __init__.py               # Package initialization
│   │   ├── main.py                   # FastAPI server entry point
│   │   ├── api.py                    # API endpoint definitions
│   │   ├── simple_chat.py            # Chat endpoint implementation
│   │   └── websocket_wiki.py         # WebSocket wiki integration
│   │
│   ├── 📄 CLIENT INTEGRATIONS
│   │   ├── openai_client.py          # OpenAI API client (ChatGPT)
│   │   ├── openrouter_client.py      # OpenRouter API client
│   │   ├── azureai_client.py         # Azure AI services client
│   │   ├── bedrock_client.py         # AWS Bedrock client
│   │   ├── dashscope_client.py       # Alibaba DashScope client
│   │   ├── google_embedder_client.py # Google Embeddings client
│   │   └── ollama_patch.py           # Local Ollama model support
│   │
│   ├── 📄 CORE MODULES
│   │   ├── config.py                 # Application configuration management
│   │   ├── prompts.py                # LLM prompt templates
│   │   ├── rag.py                    # RAG (Retrieval-Augmented Generation)
│   │   ├── data_pipeline.py          # Data processing pipeline
│   │   └── logging_config.py         # Logging configuration
│   │
│   ├── 📁 config/ - CONFIGURATION FILES
│   │   ├── embedder.json             # Embedder configuration (active)
│   │   ├── generator.json            # LLM generator configuration
│   │   ├── lang.json                 # Language settings
│   │   ├── repo.json                 # Repository settings
│   │   └── *.bak                     # Backup configurations
│   │
│   ├── 📁 tools/ - UTILITY TOOLS
│   │   ├── __init__.py
│   │   └── embedder.py               # Embedding helper functions
│   │
│   ├── 📁 logs/ - APPLICATION LOGS
│   │   ├── application.log.1-5       # Rotating log files
│   │   └── vetted_assessment.log     # Main assessment log
│   │
│   ├── 📁 migrations/ - DATABASE MIGRATIONS
│   │   └── (empty - for future DB schema versions)
│   │
│   └── 📄 DOCUMENTATION
│       ├── README.md                 # API documentation
│       └── pyproject.toml            # API package config
│
├── 📁 __pycache__/ - PYTHON CACHE (git-ignored)
│   └── (compiled Python bytecode)
│
└── 📄 DOCUMENTATION FILES (ROOT)
    ├── STYLE_GUIDE.md               # Code style standards
    ├── CONTRIBUTING.md              # Contribution guidelines
    ├── PROJECT_STRUCTURE.md         # This file
    ├── ENHANCEMENTS_SUMMARY.md      # Recent improvements
    ├── QUICK_START.md               # Quick setup guide
    ├── NEXT_STEPS.md                # Implementation roadmap
    ├── ACTION_PLAN.md               # Detailed action items
    ├── ROADMAP.md                   # Strategic roadmap
    └── INDEX.md                     # Documentation index
```

## Key Files Overview

### Frontend Layer

#### `app_langgraph.py` (796 lines)
**Purpose:** Streamlit web UI for graduate skill assessment
**Responsibilities:**
- User input collection (repo URLs, candidate info)
- Real-time progress tracking
- Results visualization with color-coded scoring
- Multi-format export (JSON, CSV, Markdown)
- 5-tab dashboard (Profile, Reports, Analysis, Data, Export)

**Key Components:**
- `initialize_session_state()` - Session management
- `log_phase()` - Progress logging
- `render_progress_timeline()` - Visual progress tracker
- `render_score_card()` - Score visualization
- `get_score_color()` - Color coding logic

**Dependencies:** Streamlit, Pandas, datetime, langgraph_agents

---

### Backend Layer

#### `langgraph_agents.py` (916 lines)
**Purpose:** LangGraph workflow orchestration for multi-agent analysis
**Responsibilities:**
- 6-agent pipeline orchestration
- State management (Pydantic models)
- LLM integration (OpenRouter, multiple models)
- Semantic document retrieval (RAG)
- Comprehensive error handling and logging

**Agent Pipeline:**
1. **Architect Node** - Repository structure analysis
2. **Detective Node** - Assessment question generation
3. **Analyst Node** - Evidence gathering from code
4. **Reporter Node** - Client-facing report generation
5. **Biographer Node** - Professional narrative synthesis
6. **Encoder Node** - Structured JSON data extraction

**State Models:**
- `ProjectAnalysisState` - Per-project analysis data
- `CandidateAssessmentState` - Complete candidate assessment

**Key Functions:**
- `compute_similarity()` - Cosine similarity calculation
- `semantic_retrieve()` - RAG-based document retrieval
- `log_agent_execution()` - Structured agent logging

**Dependencies:** LangGraph, LangChain, Pydantic, numpy

---

### API Layer

#### `api/main.py`
**Purpose:** FastAPI server entry point (planned)
**Responsibilities:**
- HTTP endpoint routing
- Request validation
- Response formatting
- CORS configuration

#### `api/config.py`
**Purpose:** Centralized configuration management
**Responsibilities:**
- Environment variable loading
- API keys and credentials
- Model configuration
- Database settings

#### `api/prompts.py`
**Purpose:** LLM prompt templates
**Responsibilities:**
- System prompts for each agent
- Prompt templates for different LLM types
- Prompt versioning and A/B testing

#### `api/rag.py`
**Purpose:** Retrieval-Augmented Generation implementation
**Responsibilities:**
- Document loading
- Embedding generation
- Semantic search
- Evidence aggregation

#### `api/data_pipeline.py`
**Purpose:** Data processing and transformation
**Responsibilities:**
- Input validation and sanitization
- Data transformation
- Output formatting
- Batch processing

---

### Client Integrations

#### Multi-LLM Support
- **`openrouter_client.py`** - OpenRouter API (primary)
- **`openai_client.py`** - OpenAI API
- **`azureai_client.py`** - Azure AI services
- **`bedrock_client.py`** - AWS Bedrock
- **`dashscope_client.py`** - Alibaba DashScope
- **`ollama_patch.py`** - Local Ollama models

#### Embeddings
- **`google_embedder_client.py`** - Google embeddings for semantic search

---

## Data Flow Architecture

```
┌─────────────────┐
│ USER INPUT      │
│ (Streamlit UI)  │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────┐
│ app_langgraph.py                │
│ (Frontend Processing)           │
├─────────────────────────────────┤
│ • Input validation              │
│ • Session state management      │
│ • Progress tracking             │
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ langgraph_agents.py             │
│ (LangGraph Orchestration)       │
├─────────────────────────────────┤
│ • 6-agent pipeline              │
│ • State management              │
│ • LLM coordination              │
├─────────────────────────────────┤
│ 1. Architect Node               │
│ 2. Detective Node               │
│ 3. Analyst Node (RAG)           │
│ 4. Reporter Node                │
│ 5. Biographer Node              │
│ 6. Encoder Node                 │
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ LLM Services                    │
│ (OpenRouter + Multi-Model)      │
├─────────────────────────────────┤
│ • openai/gpt-oss-120b           │
│ • tngtech/deepseek-r1t2-chimera │
│ • mistralai/devstral-2512       │
└─────────────────────────────────┘
         │
         ▼
┌─────────────────┐
│ RESULTS         │
│ (Exported JSON) │
└─────────────────┘
```

## Configuration Files

### `api/config/embedder.json`
Embedder service configuration:
```json
{
  "type": "google",
  "model": "text-embedding-3-small",
  "api_key": "YOUR_API_KEY"
}
```

### `api/config/generator.json`
LLM model configuration:
```json
{
  "primary_model": "openai/gpt-oss-120b",
  "reasoning_model": "tngtech/deepseek-r1t2-chimera:free"
}
```

### `api/config/repo.json`
Repository and project settings:
```json
{
  "supported_extensions": [".py", ".js", ".ts"],
  "max_file_size": 1048576,
  "timeout_seconds": 300
}
```

## Logging Architecture

**Log Files Location:** `api/logs/`

### Logging Components
- **File Handler:** Rotating log files (`application.log.1-5`, `vetted_assessment.log`)
- **Console Handler:** Real-time logging to terminal
- **Format:** `[timestamp] | logger_name | level | message`
- **Level:** INFO (configurable)

### Log Sources
- `app_langgraph.py` - UI events and phase tracking
- `langgraph_agents.py` - Agent execution and workflow
- `api/*.py` - API operations and errors

## Environment Configuration

### Required `.env` Variables
```
OPENROUTER_API_KEY=your_api_key_here
OPENAI_API_KEY=your_key_here (optional)
AZURE_API_KEY=your_key_here (optional)
GOOGLE_API_KEY=your_key_here (for embeddings)
```

### Optional Variables
```
LOG_LEVEL=INFO
DATABASE_URL=postgresql://... (for PostgreSQL)
CACHE_TYPE=redis
CACHE_REDIS_URL=redis://localhost:6379
```

## Development Workflow

### 1. Local Development
```bash
# Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run frontend
streamlit run app_langgraph.py

# Run tests
pytest
```

### 2. Code Quality
```bash
# Format
black .
isort .

# Lint
pylint *.py

# Type check
mypy --strict .
```

### 3. Deployment (Future)
```bash
# Docker build
docker build -t vetted-ai .

# Docker run
docker run -p 8501:8501 vetted-ai
```

## File Dependencies

```
app_langgraph.py
├── langgraph_agents.py
├── streamlit
├── pandas
└── datetime

langgraph_agents.py
├── api/tools/embedder.py
├── langchain_openai
├── pydantic
├── numpy
└── logging

api/main.py
├── api/config.py
├── api/api.py
├── fastapi
└── uvicorn
```

## Future Additions

Planned but not yet implemented:

```
api/
├── models/
│   ├── candidate.py          # Database models
│   └── project.py
├── database/
│   ├── __init__.py
│   └── postgres.py           # PostgreSQL layer
├── middleware/
│   ├── auth.py               # JWT authentication
│   └── rate_limit.py         # Rate limiting
└── tests/
    ├── test_agents.py
    ├── test_api.py
    └── fixtures/
        └── sample_data/
```

## Maintenance Notes

### Regular Tasks
- Review logs for errors: `tail -f api/logs/vetted_assessment.log`
- Update dependencies: `pip list --outdated`
- Monitor API costs: Check OpenRouter dashboard
- Backup configurations: `cp api/config/*.json api/config/*.bak`

### Performance Tuning
- Cache embeddings for repeated queries
- Batch similar requests together
- Monitor token usage per agent
- Profile slow operations with cProfile

### Troubleshooting
- **API errors:** Check `.env` and API keys
- **Slow performance:** Check embedder and LLM latency
- **Memory issues:** Reduce batch size or cache
- **Import errors:** Verify all packages installed

---

**Last Updated:** 2024
**Maintained By:** Development Team
**Related Docs:** [CONTRIBUTING.md](CONTRIBUTING.md), [STYLE_GUIDE.md](STYLE_GUIDE.md)
