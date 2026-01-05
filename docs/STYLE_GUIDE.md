# Code Style Guide

This document defines the coding standards and best practices for the AI Vetting Platform project.

## Python Style

### Imports Organization
Imports must be organized in the following order with blank lines between groups:

1. **Standard Library Imports** (built-in modules)
   ```python
   import os
   import sys
   from datetime import datetime
   from typing import List, Dict, Optional
   ```

2. **Third-Party Imports** (external packages)
   ```python
   import numpy as np
   from pydantic import BaseModel, Field
   from langchain_openai import ChatOpenAI
   ```

3. **Local Imports** (project modules)
   ```python
   from api.tools.embedder import get_embedder
   from langgraph_agents import LangGraphAgents
   ```

### Type Hints

All function signatures must include type hints:

```python
def compute_similarity(query_vec: List[float], doc_vec: List[float]) -> float:
    """Calculate similarity between vectors."""
    pass

def semantic_retrieve(documents: List[Document], query: str, top_k: int = 5) -> List[Document]:
    """Retrieve relevant documents."""
    pass
```

### Docstrings

Use Google-style docstrings for all functions and classes:

```python
def function_name(param1: str, param2: int = 5) -> Dict[str, Any]:
    """Brief one-line summary.
    
    Extended description explaining the purpose and behavior
    of the function across multiple lines if needed.
    
    Args:
        param1: Description of param1
        param2: Description of param2 (default: 5)
        
    Returns:
        Description of return value and its structure
        
    Raises:
        ValueError: When input validation fails
        Exception: When processing fails
        
    Example:
        >>> result = function_name("test", 10)
        >>> print(result)
    """
    pass
```

### Class Documentation

```python
class MyClass(BaseModel):
    """Brief class description.
    
    Extended description of the class purpose and usage.
    
    Attributes:
        attribute1: Description of attribute1
        attribute2: Description of attribute2
    """
    attribute1: str
    attribute2: int = Field(default=0)
    
    def method_name(self) -> None:
        """Brief method description."""
        pass
```

## Naming Conventions

- **Functions & Variables**: `snake_case`
  ```python
  def get_user_profile(): pass
  user_data = {}
  ```

- **Classes**: `PascalCase`
  ```python
  class UserProfile: pass
  class LangGraphAgents: pass
  ```

- **Constants**: `UPPER_SNAKE_CASE`
  ```python
  MAX_RETRIES = 3
  API_TIMEOUT = 30
  ```

- **Private Methods**: Leading underscore
  ```python
  def _internal_helper(): pass
  def _validate_input(): pass
  ```

## Code Organization

### File Structure

Each Python file should follow this structure:

```python
# ============================================================================
# File Header (1 line - file purpose)
# ============================================================================

# Section 1: Imports (organized as above)
import os
from typing import List

from pydantic import BaseModel
from langchain_openai import ChatOpenAI

from api.tools.embedder import get_embedder

# ============================================================================
# CONSTANTS & CONFIGURATION
# ============================================================================
# Global configuration and constants

MAX_RETRIES = 3
DEFAULT_TIMEOUT = 30

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
# Helper functions used throughout the module

def helper_function() -> str:
    """Brief description."""
    pass

# ============================================================================
# MAIN CLASSES
# ============================================================================
# Core classes implementing business logic

class MainClass:
    """Main class description."""
    pass

# ============================================================================
# MAIN EXECUTION
# ============================================================================
# Entry point and main logic

if __name__ == "__main__":
    pass
```

### Section Headers

Use consistent section headers with this format:

```python
# ============================================================================
# SECTION NAME
# ============================================================================
# Optional: Brief description of this section
```

## Error Handling

Always use specific exception types:

```python
def process_data(data: dict) -> str:
    """Process data with proper error handling."""
    try:
        if not data:
            raise ValueError("Data cannot be empty")
        
        result = complex_operation(data)
        return result
        
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return "default_value"
```

## Logging

Use structured logging with consistent format:

```python
import logging

logger = logging.getLogger(__name__)

# Info level for normal operations
logger.info(f"Processing {project_id}")

# Debug level for detailed information
logger.debug(f"State: {state}")

# Warning level for unexpected situations
logger.warning(f"Timeout warning: {duration}s")

# Error level for failures
logger.error(f"Failed to process: {error}")
```

## Docstring Examples

### Function with Multiple Returns

```python
def analyze_project(repo_url: str) -> Dict[str, Any]:
    """Analyze project structure and generate assessment.
    
    Args:
        repo_url: Repository URL to analyze
        
    Returns:
        Dictionary containing:
            - blueprint: Technical architecture blueprint
            - questions: Assessment questions list
            - evidence: Gathered evidence summary
            
    Raises:
        ValueError: If repo_url is invalid
        ConnectionError: If repository is unreachable
    """
    pass
```

### Function with Complex Logic

```python
def semantic_retrieve(documents: List[Document], 
                     query: str, 
                     top_k: int = 5) -> List[Document]:
    """Retrieve most relevant documents using semantic similarity.
    
    Uses cosine similarity between query embedding and document embeddings
    to rank and return the top-k most relevant documents.
    
    Args:
        documents: List of documents to search
        query: Search query string
        top_k: Number of top results to return (default: 5)
        
    Returns:
        List of Document objects ranked by relevance (up to top_k)
        
    Raises:
        ValueError: If documents list is empty
        Exception: If embedder fails
        
    Note:
        - Documents must have vector embeddings pre-computed
        - Returns empty list if embedder is unavailable
    """
    pass
```

## Performance Considerations

1. **Avoid unnecessary nested loops** - Use list comprehensions when possible
2. **Cache expensive computations** - Reuse results within request context
3. **Use type hints** - Enables static analysis and optimization
4. **Log strategically** - Balance observability with performance

## Version Control Guidelines

### Commit Messages

Follow this format:
```
[CATEGORY] Brief description

Optional: Detailed explanation of changes and why they were made.

Type: feature/bugfix/refactor/docs/test
Related: #issue_number
```

Examples:
```
[FEATURE] Add semantic retrieval for RAG

Implements cosine similarity-based document retrieval using embeddings.
Adds caching layer for embeddings to improve performance.

Type: feature
Related: #42
```

## Code Review Checklist

Before submitting PR, verify:

- [ ] All functions have type hints
- [ ] All classes and functions have docstrings
- [ ] Imports are organized correctly
- [ ] No unused imports or variables
- [ ] Error handling is comprehensive
- [ ] Logging is appropriate
- [ ] Code follows naming conventions
- [ ] Section headers are consistent
- [ ] No hardcoded values (use constants)
- [ ] Tests are included for new features

## Tools & Automation

### Auto-formatting

```bash
# Format code with black
black .

# Sort imports
isort .
```

### Linting

```bash
# Check code quality
pylint *.py

# Type checking
mypy --strict .
```

## Questions?

Refer to this guide when uncertain. For significant deviations, discuss in team meetings before implementing.
