# Vetted.ai FastAPI Application

Professional FastAPI application for AI-powered graduate skill assessment and intelligent client matching.

## Overview

This application serves two primary functions:
1.  **Candidate Assessment**: Automatically analyzes GitHub repositories to build deep technical profiles of candidates.
2.  **Client Matching**: Matches client project descriptions against a pool of vetted candidates using a multi-stage reasoning pipeline.

## Features

- **Dual-Pipeline Architecture**: Separate workflows for candidate vetting and project matching.
- **7-Agent Assessment Pipeline**: Ingestion → Architect → Detective → Analyst → Reporter → Biographer → Encoder.
- **4-Stage Matching Pipeline**: SQL Retrieval → Vector Re-ranking → Reasoning Debate → Synthesis.
- **Modern Web Interface**: Built with Tailwind CSS and custom styling for real-time tracking.
- **Multi-Agent Reasoning**: Uses LangGraph to orchestrate debate between AI agents for high-quality matches.
- **Real-time Updates**: Live logs and progress tracking via WebSockets.

## Project Structure

```
fastapi_app/
├── main.py                 # Assessment Pipeline orchestrator & UI routes
├── client_routes.py        # Client Matching Pipeline routes
├── langgraph_agents.py     # Agent definitions for Candidate Assessment
├── matching/               # Logic for the Client Matching Pipeline
│   ├── custom_sql_agent.py    # Stage 1: SQL Retrieval
│   ├── vector_search.py       # Stage 2: Semantic Search
│   ├── reasoning_agent.py     # Stage 3: Multi-Agent Debate
│   └── synthesis_agent.py     # Stage 4: Final Briefs
├── api/                    # Core utilities and data pipelines
│   ├── data_pipeline.py       # Repo cloning & processing
│   └── config.py              # LLM/Embedder configurations
├── database/               # Database connectors
│   ├── supabase_client.py     # Structured data (Postgres)
│   └── qdrant_client.py       # Vector data
├── static/                 # Frontend assets (JS, CSS)
└── templates/              # Jinja2 HTML templates
```

## Installation

1. **Install Dependencies**:
```bash
pip install -r requirements.txt
```

2. **Set Environment Variables**:
Create a `.env` file in the project root with your API keys:
```env
OPENROUTER_API_KEY=your_key
GOOGLE_API_KEY=your_key
SUPABASE_URL=your_url
SUPABASE_SERVICE_KEY=your_key
QDRANT_URL=your_url
QDRANT_API_KEY=your_key
```

## Usage

### Candidate Assessment
1. Open `http://localhost:8000`.
2. Enter GitHub repository URLs (1-5 URLs).
3. Monitor the 7-stage pipeline as it builds the candidate profile.

### Client Matching
1. Use the `/api/client/match` endpoint (POST) with a project description.
2. The system will:
   - Filter candidates by tech stack via SQL.
   - Re-rank using semantic similarity.
   - Run a multi-agent debate to validate the best fits.
   - Return a ranked list with detailed suitability briefs.

## Technology Stack

- **Backend**: FastAPI, LangGraph, LangChain, Pydantic.
- **AI/LLM**: OpenRouter (LLMs), Google (Embeddings).
- **Storage**: Supabase (Postgres), Qdrant (Vector DB).
- **Frontend**: Tailwind CSS, Vanilla JavaScript.

## License

Copyright © 2026 Vetted.ai


## Features

- **Modern Web Interface**: Built with Tailwind CSS and custom styling
- **Real-time Progress Tracking**: Live updates during assessment
- **6-Agent Pipeline**: Ingestion → Architect → Detective → Analyst → Reporter → Biographer → Encoder
- **Professional UI/UX**: Clean, responsive design with smooth animations
- **Export Options**: Download results as JSON, Markdown, or logs

## Installation

1. **Install Dependencies**:
```bash
pip install fastapi uvicorn jinja2 python-multipart aiofiles
```

2. **Set Environment Variables**:
Create a `.env` file in the project root with:
```env
OPENROUTER_API_KEY=your_key_here
GOOGLE_API_KEY=your_key_here
```

## Running the Application

### Development Mode (with auto-reload):
```bash
python main.py
```

### Production Mode:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

### With custom settings:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

## Usage

1. **Open Browser**: Navigate to `http://localhost:8000`

2. **Enter Repository URLs**: Add 1-5 GitHub repository URLs (one per line)

3. **Start Assessment**: Click "Start Assessment" button

4. **Monitor Progress**: Watch real-time logs and phase progression

5. **View Results**: Once complete, explore the results in different tabs:
   - **Profile**: Professional narrative
   - **Data**: Structured skill data
   - **Projects**: Detailed project analysis
   - **Export**: Download results

## API Endpoints

### REST API

- `POST /api/assessments` - Start new assessment
- `GET /api/assessments/{id}` - Get assessment status
- `GET /api/assessments/{id}/result` - Get completed results
- `GET /api/assessments/{id}/logs` - Get assessment logs
- `DELETE /api/assessments/{id}` - Delete assessment
- `GET /api/assessments` - List all assessments

### WebSocket

- `WS /ws/{assessment_id}` - Real-time assessment updates

## Technology Stack

### Backend
- **FastAPI** - Modern Python web framework
- **Jinja2** - Template engine
- **LangGraph** - Multi-agent orchestration
- **LangChain** - LLM integration
- **Pydantic** - Data validation

### Frontend
- **Tailwind CSS** - Utility-first CSS framework
- **Vanilla JavaScript** - No framework dependencies
- **Font Awesome** - Icon library
- **Google Fonts** - Inter font family

## Architecture

### Agent Pipeline Flow

```
1. Ingestion     → Clone and index repository
2. Architect     → Analyze project structure
3. Detective     → Generate assessment questions
4. Analyst       → Gather evidence from code
5. Reporter      → Create project report
6. Biographer    → Synthesize narrative
7. Encoder       → Extract structured data
```

### State Management

- **In-Memory Storage**: Assessment state stored in dictionaries (use Redis/DB for production)
- **Background Tasks**: Async processing using FastAPI BackgroundTasks
- **WebSocket Connections**: Real-time updates to connected clients

## Development

### Project Layout

This follows standard FastAPI conventions:

```
fastapi_app/
├── main.py              # Application entry point
├── templates/           # HTML templates (Jinja2)
│   └── index.html
├── static/             # Static files
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── main.js
└── README.md
```

### Adding New Features

1. **New API Endpoint**: Add route in `main.py`
2. **New UI Component**: Update `templates/index.html`
3. **Custom Styling**: Modify `static/css/style.css`
4. **Frontend Logic**: Update `static/js/main.js`

## Production Deployment

### Using Docker

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Environment Variables

Required:
- `OPENROUTER_API_KEY` - OpenRouter API key for LLM access
- `GOOGLE_API_KEY` - Google API key for embeddings

Optional:
- `PORT` - Server port (default: 8000)
- `HOST` - Server host (default: 0.0.0.0)
- `WORKERS` - Number of worker processes

## Troubleshooting

### Common Issues

1. **Template Not Found**:
   - Check `TEMPLATES_DIR` path in `main.py`
   - Ensure `templates/index.html` exists

2. **Static Files Not Loading**:
   - Verify `STATIC_DIR` path in `main.py`
   - Check file paths in HTML templates

3. **Import Errors**:
   - Ensure parent directory is in Python path
   - Check `langgraph_agents.py` is accessible

4. **API Key Errors**:
   - Verify `.env` file exists with correct keys
   - Check environment variables are loaded

## License

Copyright © 2026 Vetted.ai

## Support

For issues or questions, please contact the development team.
