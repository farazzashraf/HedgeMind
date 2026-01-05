# Contributing Guidelines

Thank you for contributing to the AI Vetting Platform! This guide helps ensure consistency and quality across the codebase.

## Getting Started

### Setup Development Environment

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd vetted-ai
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Setup environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

## Development Workflow

### 1. Create a Feature Branch

```bash
git checkout -b feature/your-feature-name
# or for bugfixes
git checkout -b bugfix/your-bugfix-name
```

### 2. Make Changes

Follow the [STYLE_GUIDE.md](STYLE_GUIDE.md) for code standards:
- Add type hints to all functions
- Include comprehensive docstrings
- Organize imports properly
- Add comments for complex logic

### 3. Test Your Changes

```bash
# Run existing tests
pytest

# Run tests with coverage
pytest --cov=. --cov-report=html

# Type checking
mypy --strict .

# Code linting
pylint *.py

# Format code
black .
isort .
```

### 4. Commit Your Changes

Follow commit message format:
```
[CATEGORY] Brief description

Detailed explanation of the change and why it was made.

Type: feature|bugfix|refactor|docs|test
Related: #issue_number (if applicable)
```

Example:
```bash
git add .
git commit -m "[FEATURE] Implement semantic retrieval

Added cosine similarity-based document retrieval using embeddings.
Includes caching layer to improve performance on repeated queries.

Type: feature
Related: #42"
```

### 5. Push and Create Pull Request

```bash
git push origin feature/your-feature-name
```

Then create a PR on GitHub with:
- Clear title and description
- Reference to related issues
- Summary of changes
- Testing notes

## Code Standards

### Python Style

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use type hints for all function signatures
- Maximum line length: 100 characters
- Use `snake_case` for functions/variables, `PascalCase` for classes

### Documentation

Every function and class must have:

```python
def function_name(param: str) -> int:
    """Brief one-line description.
    
    Extended description if needed.
    
    Args:
        param: Parameter description
        
    Returns:
        Return value description
        
    Raises:
        ValueError: When value is invalid
    """
    pass
```

### Error Handling

- Use specific exception types
- Always log errors
- Provide meaningful error messages
- Include recovery instructions when possible

### Logging

```python
import logging
logger = logging.getLogger(__name__)

# Use appropriate levels
logger.debug("Detailed information for debugging")
logger.info("General informational message")
logger.warning("Warning message about potential issues")
logger.error("Error that occurred during execution")
```

## File Organization

```
vetted-ai/
├── app_langgraph.py          # Streamlit frontend
├── langgraph_agents.py       # LangGraph backend
├── api/
│   ├── main.py              # API entry point
│   ├── config.py            # Configuration
│   └── tools/               # Utility tools
├── requirements.txt          # Python dependencies
├── .env.example             # Environment template
├── .gitignore              # Git ignore rules
├── STYLE_GUIDE.md          # Code style standards
├── CONTRIBUTING.md         # This file
└── README.md               # Project documentation
```

## Pull Request Process

1. **Update documentation** if API or behavior changes
2. **Add tests** for new features (aim for 80%+ coverage)
3. **Ensure all tests pass** locally before submitting
4. **Request review** from maintainers
5. **Address feedback** and push updates
6. **Get approval** before merging

## Code Review Checklist

Reviewers will verify:

- [ ] Code follows style guide
- [ ] Functions have type hints and docstrings
- [ ] Error handling is appropriate
- [ ] Tests are comprehensive
- [ ] No hardcoded values
- [ ] Comments explain complex logic
- [ ] No performance regressions
- [ ] Documentation is updated

## Common Issues & Solutions

### Issue: Import organization errors
**Solution:** Run `isort .` to auto-organize imports

### Issue: Formatting inconsistencies
**Solution:** Run `black .` to auto-format code

### Issue: Type checking failures
**Solution:** Add type hints or use `# type: ignore` with explanation

### Issue: Tests failing locally
**Solution:** Ensure `.env` is configured and all dependencies installed

## Debugging Tips

1. **Enable debug logging**
   ```python
   logging.getLogger().setLevel(logging.DEBUG)
   ```

2. **Use pdb for debugging**
   ```python
   import pdb; pdb.set_trace()
   ```

3. **Check environment variables**
   ```bash
   echo $OPENROUTER_API_KEY  # Unix/Mac
   echo %OPENROUTER_API_KEY% # Windows
   ```

4. **View application logs**
   ```bash
   tail -f vetted_assessment.log
   ```

## Performance Considerations

- Profile code using `cProfile` for bottlenecks
- Cache expensive embeddings/API calls
- Use batch operations when possible
- Monitor token usage and API costs

## Security Guidelines

- Never commit `.env` files with secrets
- Rotate API keys regularly
- Validate user input
- Use HTTPS for external connections
- Sanitize error messages in logs

## Questions or Need Help?

1. Check existing documentation
2. Review similar implementations in codebase
3. Open an issue with detailed questions
4. Contact team lead for clarification

## License

By contributing, you agree that your contributions will be licensed under the project's license.

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Help others learn and grow
- Report issues professionally

Thank you for making this project better! 🎉
