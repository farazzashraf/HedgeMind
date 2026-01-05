# 🎯 Vetted.ai - AI-Powered Developer Assessment Platform

An intelligent assessment platform that analyzes GitHub repositories using a **6-agent LangGraph pipeline** to generate comprehensive candidate evaluations.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-purple.svg)
![Tests](https://img.shields.io/badge/Tests-69%20Passing-success.svg)

## 🏗️ Architecture

```
┌─────────────┐   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐
│  INGESTION  │ → │  ARCHITECT  │ → │  DETECTIVE  │ → │   ANALYST   │
│ Clone/Index │   │  Blueprint  │   │  Questions  │   │  Evidence   │
└─────────────┘   └─────────────┘   └─────────────┘   └─────────────┘
                                                              ↓
                  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐
                  │   ENCODER   │ ← │ BIOGRAPHER  │ ← │  REPORTER   │
                  │ Structured  │   │  Narrative  │   │   Report    │
                  └─────────────┘   └─────────────┘   └─────────────┘
```

### The 6-Agent Pipeline

| Agent          | Role                           | Output                  |
| -------------- | ------------------------------ | ----------------------- |
| **Ingestion**  | Clones repo, indexes files     | Document database       |
| **Architect**  | Analyzes project structure     | Technical blueprint     |
| **Detective**  | Generates assessment questions | Question list           |
| **Analyst**    | Gathers evidence from code     | Evidence with file refs |
| **Reporter**   | Writes detailed report         | Per-project assessment  |
| **Biographer** | Creates professional narrative | Candidate biography     |
| **Encoder**    | Extracts structured data       | JSON with skills/scores |

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- OpenRouter API Key (or OpenAI-compatible API)
- Google API Key (for embeddings)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/vetted-ai.git
cd vetted-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys
```

### Running the Application

```bash
# Start the FastAPI server
cd fastapi_app
python main.py

# Open browser at http://localhost:8000
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=fastapi_app/langgraph_agents --cov-report=term-missing
```

## 📁 Project Structure

```
vetted-ai/
├── fastapi_app/           # Main FastAPI application
│   ├── main.py            # FastAPI server & endpoints
│   ├── langgraph_agents.py # 6-agent LangGraph pipeline
│   ├── api/               # Core API modules
│   │   ├── data_pipeline.py
│   │   ├── rag.py
│   │   └── ...
│   ├── static/            # CSS, JS assets
│   └── templates/         # Jinja2 HTML templates
├── tests/                 # Test suite (69 tests)
│   ├── conftest.py
│   ├── test_agents.py
│   ├── test_helpers.py
│   ├── test_integration.py
│   └── test_states.py
├── docs/                  # Documentation
├── docker-compose.yml     # Docker configuration
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🎨 Features

### Web Interface
- **Repository Input**: Add 1-5 GitHub repository URLs
- **Real-time Progress**: Live log streaming with phase timeline
- **Results Dashboard**: 5-tab interface (Profile, Reports, Data, Projects, Export)
- **Export Options**: JSON, Markdown, and log downloads

### API Endpoints

| Method | Endpoint                       | Description          |
| ------ | ------------------------------ | -------------------- |
| `POST` | `/api/assessments`             | Start new assessment |
| `GET`  | `/api/assessments/{id}`        | Get status & logs    |
| `GET`  | `/api/assessments/{id}/result` | Get final results    |
| `POST` | `/api/assessments/{id}/stop`   | Stop assessment      |
| `WS`   | `/ws/{id}`                     | Real-time WebSocket  |

## 🧪 Test Coverage

- **69 tests** covering:
  - Helper functions (12 tests)
  - State classes (15 tests)
  - Agent nodes (23 tests)
  - Integration tests (19 tests)
- **Repository scenarios**: 1, 2, 3, 4, 5 repos tested
- **84% coverage** on langgraph_agents.py

## 🔧 Configuration

### Environment Variables

```env
OPENROUTER_API_KEY=your_openrouter_key
GOOGLE_API_KEY=your_google_key
```

### Supported Embedders
- Google (default)
- OpenAI
- Ollama (local)

## 📚 Documentation

See the [docs/](docs/) folder for:
- [Quick Start Guide](docs/QUICK_START.md)
- [Project Structure](docs/PROJECT_STRUCTURE.md)
- [Contributing Guide](docs/CONTRIBUTING.md)
- [Roadmap](docs/ROADMAP.md)

## 🐳 Docker

```bash
# Build and run with Docker Compose
docker-compose up --build

# Access at http://localhost:8000
```

## 📄 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

Contributions welcome! Please read [CONTRIBUTING.md](docs/CONTRIBUTING.md) first.
