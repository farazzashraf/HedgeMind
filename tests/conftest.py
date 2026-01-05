"""
Pytest configuration and shared fixtures for Vetted.ai tests.
"""

import pytest
import sys
import os

# Add project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), '..', 'fastapi_app'))


# ============================================================================
# PYTEST CONFIGURATION
# ============================================================================

def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )


# ============================================================================
# SAMPLE DATA FIXTURES
# ============================================================================

@pytest.fixture
def sample_document():
    """Create a sample Document object for testing."""
    from adalflow.core.types import Document

    return Document(
        text="def hello_world():\n    print('Hello, World!')",
        meta_data={
            "file_path": "src/main.py",
            "type": "python",
            "repo_url": "https://github.com/test/repo"
        }
    )


@pytest.fixture
def sample_documents():
    """Create a list of sample Document objects for testing."""
    from adalflow.core.types import Document

    return [
        Document(
            text="def calculate_sum(a, b):\n    return a + b",
            meta_data={"file_path": "src/utils.py", "type": "python"},
            vector=[0.1, 0.2, 0.3, 0.4, 0.5]
        ),
        Document(
            text='{"name": "test-project", "version": "1.0.0"}',
            meta_data={"file_path": "package.json", "type": "json"},
            vector=[0.2, 0.3, 0.4, 0.5, 0.6]
        ),
        Document(
            text="# Test Project\n\nThis is a test project README.",
            meta_data={"file_path": "README.md", "type": "markdown"},
            vector=[0.3, 0.4, 0.5, 0.6, 0.7]
        ),
    ]


@pytest.fixture
def sample_project_state():
    """Create a sample ProjectAnalysisState for testing."""
    from langgraph_agents import ProjectAnalysisState
    from adalflow.core.types import Document

    return ProjectAnalysisState(
        project_id="test_project_1",
        repo_url="https://github.com/test/sample-repo",
        docs=[
            Document(
                text="def main():\n    app = Flask(__name__)\n    return app",
                meta_data={"file_path": "app.py", "type": "python"}
            ),
            Document(
                text='{"name": "sample-app", "dependencies": {"flask": "2.0.0"}}',
                meta_data={"file_path": "package.json", "type": "json"}
            ),
            Document(
                text="# Sample App\n\nA Flask web application with REST API.",
                meta_data={"file_path": "README.md", "type": "markdown"}
            ),
        ],
        blueprint="",
        questions=[],
        evidence="",
        report=""
    )


@pytest.fixture
def sample_candidate_state():
    """Create a sample CandidateAssessmentState for testing."""
    from langgraph_agents import CandidateAssessmentState

    return CandidateAssessmentState(
        candidate_id="candidate_123",
        repo_urls=[
            "https://github.com/test/project1",
            "https://github.com/test/project2"
        ],
        projects=[],
        biography="",
        encoded_data={},
        final_report="",
        current_phase="input"
    )


@pytest.fixture
def sample_blueprint():
    """Sample blueprint output from architect agent."""
    return """## Technical Skills Profile

**Tech Stack Identified**: Python, Flask, PostgreSQL, Docker, Redis

**Project Complexity**: Intermediate

**Domain Expertise**: Web API Development, Backend Services

**Architecture Quality**: Good - follows MVC pattern, proper separation of concerns

**Notable Strengths**:
- Clean code structure
- Good use of environment variables
- Proper error handling

**First Impressions**: Strong candidate for backend development work."""


@pytest.fixture
def sample_questions():
    """Sample questions output from detective agent."""
    return [
        "How does the candidate handle database connection pooling in their Flask application?",
        "What testing strategy is evident in the project structure?",
        "How does the candidate implement error handling and logging?",
        "What deployment considerations are visible in the project configuration?"
    ]


# ============================================================================
# MOCK FIXTURES
# ============================================================================

@pytest.fixture
def mock_embedder(mocker):
    """Mock the embedder to avoid API calls during tests."""
    mock = mocker.patch('langgraph_agents.get_embedder')
    mock.return_value = lambda x: [0.1] * 768  # Return dummy embedding
    return mock


@pytest.fixture
def mock_llm_response(mocker):
    """Mock LLM responses for testing without API calls."""
    class MockResponse:
        def __init__(self, content):
            self.content = content

    return MockResponse
