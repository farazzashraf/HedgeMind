# Quick Reference Guide

Fast lookup guide for common tasks and important information.

## Quick Links

| Topic | File |
|-------|------|
| **Getting Started** | [QUICK_START.md](QUICK_START.md) |
| **Code Style Standards** | [STYLE_GUIDE.md](STYLE_GUIDE.md) |
| **How to Contribute** | [CONTRIBUTING.md](CONTRIBUTING.md) |
| **Project Structure** | [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) |
| **Cleanup Summary** | [CODE_CLEANUP_SUMMARY.md](CODE_CLEANUP_SUMMARY.md) |
| **Strategic Roadmap** | [ROADMAP.md](ROADMAP.md) |
| **Next Steps** | [NEXT_STEPS.md](NEXT_STEPS.md) |

## Environment Setup (5 minutes)

```bash
# 1. Clone repository
git clone <repo-url>
cd vetted-ai

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Setup environment variables
cp .env.example .env
# Edit .env with your API keys

# 5. Run application
streamlit run app_langgraph.py
```

## Code Style Essentials

### Function Template
```python
def function_name(param1: str, param2: int = 5) -> Dict[str, Any]:
    """Brief description.
    
    Args:
        param1: Parameter description
        param2: Parameter description
        
    Returns:
        Description of return value
    """
    pass
```

### Import Order
```python
# 1. Standard Library
import os
from datetime import datetime

# 2. Third-Party
import streamlit as st

# 3. Local
from langgraph_agents import LangGraphAgents
```

### Type Hints
```python
# Basic types
name: str
count: int
price: float
is_active: bool

# Collections
items: List[str]
mapping: Dict[str, int]
optional_value: Optional[str] = None

# Functions
def process(data: List[str]) -> Dict[str, Any]:
    pass
```

## Common Commands

### Development
```bash
# Format code
black .

# Sort imports
isort .

# Check types
mypy --strict .

# Lint code
pylint *.py

# Run tests
pytest

# Run tests with coverage
pytest --cov=. --cov-report=html
```

### Git Workflow
```bash
# Create feature branch
git checkout -b feature/feature-name

# Commit changes
git add .
git commit -m "[FEATURE] Brief description"

# Push and create PR
git push origin feature/feature-name
```

### Testing
```bash
# Run all tests
pytest

# Run specific test file
pytest test_agents.py

# Run with verbose output
pytest -v

# Run with coverage report
pytest --cov
```

## File Locations

### Frontend
- **UI Code:** `app_langgraph.py`
- **Styling:** Lines 36-75 in `app_langgraph.py`

### Backend
- **Agent Logic:** `langgraph_agents.py`
- **Configuration:** `api/config/`
- **Prompts:** `api/prompts.py`
- **API Clients:** `api/*_client.py`

### Logs
- **Log Files:** `api/logs/vetted_assessment.log`
- **Rotating Logs:** `api/logs/application.log.1-5`

### Configuration
- **Environment:** `.env`
- **API Config:** `api/config/generator.json`
- **Embedder Config:** `api/config/embedder.json`

## Architecture Overview

```
Streamlit UI (app_langgraph.py)
         ↓
LangGraph Backend (langgraph_agents.py)
         ↓
6-Agent Pipeline
  1. Architect     → Repository analysis
  2. Detective     → Question generation
  3. Analyst       → Evidence gathering (RAG)
  4. Reporter      → Report creation
  5. Biographer    → Biography synthesis
  6. Encoder       → JSON extraction
         ↓
OpenRouter API
  - Primary: openai/gpt-oss-120b
  - Reasoning: tngtech/deepseek-r1t2-chimera
  - Fallback: mistralai/devstral-2512
```

## Logging

### Basic Logging
```python
import logging
logger = logging.getLogger(__name__)

# Different severity levels
logger.debug("Detailed debug info")
logger.info("General information")
logger.warning("Warning message")
logger.error("Error occurred")
```

### Check Logs
```bash
# View current log
cat api/logs/vetted_assessment.log

# Follow log updates
tail -f api/logs/vetted_assessment.log

# Search logs
grep "ERROR" api/logs/vetted_assessment.log

# Line count
wc -l api/logs/vetted_assessment.log
```

## Debugging

### Debug Mode
```python
import logging
logging.getLogger().setLevel(logging.DEBUG)
```

### Breakpoint
```python
import pdb
pdb.set_trace()  # Python will pause here for debugging
```

### Print Debugging
```python
print(f"Variable: {variable}")
print(f"Type: {type(variable)}")
print(f"Value: {variable}, Expected: {expected}")
```

## Performance Tips

### Caching
```python
# Cache expensive operations
@functools.lru_cache(maxsize=128)
def expensive_function(param):
    return compute(param)
```

### Batch Operations
```python
# Process multiple items together
results = [process(item) for item in items]  # Good
# vs
for item in items:
    results.append(process(item))  # Less efficient
```

### Token Usage
```python
# Monitor API token usage
# Check OpenRouter dashboard regularly
# Optimize prompts to reduce tokens
# Use appropriate models for each task
```

## Error Handling

### Try-Except Pattern
```python
try:
    result = risky_operation()
except ValueError as e:
    logger.error(f"Validation failed: {e}")
    return default_value
except Exception as e:
    logger.error(f"Unexpected error: {e}")
    raise
```

### Validation
```python
# Validate inputs early
if not data:
    raise ValueError("Data cannot be empty")
if not isinstance(data, list):
    raise TypeError("Data must be a list")
```

## Database (Future)

### Models Location
```
api/models/
  ├── candidate.py
  ├── project.py
  └── assessment.py
```

### Migrations
```bash
# Create migration
alembic revision --autogenerate -m "Migration name"

# Apply migration
alembic upgrade head

# Rollback migration
alembic downgrade -1
```

## Testing

### Test Structure
```python
import pytest

class TestFunctionName:
    def test_basic_operation(self):
        assert result == expected
        
    def test_error_handling(self):
        with pytest.raises(ValueError):
            function_with_error()
```

### Run Tests
```bash
# All tests
pytest

# Specific test
pytest test_agents.py::test_architect

# With coverage
pytest --cov --cov-report=html
```

## API Endpoints (Future)

### Base URL
```
http://localhost:8000/api/v1
```

### Common Endpoints
```
POST /assess          # Submit assessment request
GET /results/:id      # Retrieve assessment results
GET /status/:id       # Check assessment status
DELETE /assessment/:id # Cancel assessment
```

## Troubleshooting

### Issue: Import errors
**Solution:** Run `pip install -r requirements.txt`

### Issue: API key not found
**Solution:** Check `.env` file exists and is configured

### Issue: Slow performance
**Solution:** Check logs, monitor LLM latency, optimize prompts

### Issue: Out of memory
**Solution:** Reduce batch size, clear cache, restart application

### Issue: Tests failing
**Solution:** Verify all dependencies installed, check environment

## Key Statistics

- **Codebase Size:** ~2000 lines of production code
- **Documentation:** 10+ guides and references
- **Agent Pipeline:** 6 specialized agents
- **API Models:** 3 (primary, reasoning, fallback)
- **Supported Languages:** Python 3.11+

## Important Files

| File | Purpose | Size | Status |
|------|---------|------|--------|
| app_langgraph.py | Streamlit UI | 800L | ✅ Production |
| langgraph_agents.py | LangGraph backend | 916L | ✅ Production |
| api/config.py | Configuration | TBD | 🟡 Planned |
| api/main.py | FastAPI server | TBD | 🟡 Planned |
| requirements.txt | Dependencies | 70L | ✅ Updated |
| STYLE_GUIDE.md | Code standards | 250L | ✅ New |
| CONTRIBUTING.md | Guidelines | 300L | ✅ New |

## Calendar & Deadlines

- **Phase 1 (Quick Wins):** 5 days
  - Code cleanup ✅ (Completed)
  - Testing setup
  - Documentation
  
- **Phase 2 (MVP):** 2 weeks
  - Database implementation
  - API endpoints
  - Authentication
  
- **Phase 3 (Enterprise):** 4 weeks
  - Docker containerization
  - Cloud deployment
  - CI/CD pipeline

## Support & Questions

1. **Documentation:** Check related guide files
2. **Code Examples:** Look at existing implementations
3. **Debugging:** Enable debug logging and check logs
4. **Team:** Discuss in standup meetings

## Quick Checklist

Before committing code:
- [ ] Code follows STYLE_GUIDE.md
- [ ] Type hints added
- [ ] Docstrings complete
- [ ] Tests written
- [ ] Imports organized
- [ ] No unused code
- [ ] Error handling included
- [ ] Logging added
- [ ] No hardcoded values

---

**Last Updated:** 2024  
**Maintained By:** Development Team  
**Version:** 1.0
