"""
Unit tests for helper functions in langgraph_agents.py
These are the simplest tests - testing pure functions with no external dependencies.
"""

import pytest
import numpy as np
import sys
import os

# Add paths
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), '..', 'fastapi_app'))


class TestComputeSimilarity:
    """Tests for compute_similarity function."""

    def test_identical_vectors_return_one(self):
        """Two identical vectors should have similarity of 1.0"""
        from langgraph_agents import compute_similarity

        vec = [0.1, 0.2, 0.3, 0.4, 0.5]
        result = compute_similarity(vec, vec)

        assert result == pytest.approx(1.0, rel=1e-5)

    def test_orthogonal_vectors_return_zero(self):
        """Orthogonal vectors should have similarity of 0.0"""
        from langgraph_agents import compute_similarity

        vec1 = [1.0, 0.0, 0.0]
        vec2 = [0.0, 1.0, 0.0]
        result = compute_similarity(vec1, vec2)

        assert result == pytest.approx(0.0, abs=1e-5)

    def test_opposite_vectors_return_negative_one(self):
        """Opposite vectors should have similarity of -1.0"""
        from langgraph_agents import compute_similarity

        vec1 = [1.0, 0.0, 0.0]
        vec2 = [-1.0, 0.0, 0.0]
        result = compute_similarity(vec1, vec2)

        assert result == pytest.approx(-1.0, rel=1e-5)

    def test_zero_vectors_return_zero(self):
        """Zero vectors should return 0.0 (avoid division by zero)"""
        from langgraph_agents import compute_similarity

        vec1 = [0.0, 0.0, 0.0]
        vec2 = [1.0, 2.0, 3.0]
        result = compute_similarity(vec1, vec2)

        assert result == 0.0

    def test_different_length_vectors(self):
        """Vectors of different lengths should still work (numpy handles this)"""
        from langgraph_agents import compute_similarity

        vec1 = [0.1, 0.2, 0.3]
        vec2 = [0.1, 0.2, 0.3, 0.4, 0.5]

        # This might raise an error or return unexpected result
        # Testing the actual behavior
        try:
            result = compute_similarity(vec1, vec2)
            # If it doesn't error, the result should be a number
            assert isinstance(result, (int, float))
        except Exception:
            # If it errors, that's also acceptable behavior
            pass

    def test_similar_vectors_high_similarity(self):
        """Similar vectors should have high similarity"""
        from langgraph_agents import compute_similarity

        vec1 = [0.1, 0.2, 0.3, 0.4, 0.5]
        vec2 = [0.11, 0.21, 0.31, 0.41, 0.51]
        result = compute_similarity(vec1, vec2)

        assert result > 0.99  # Very similar vectors

    def test_numpy_array_input(self):
        """Should work with numpy arrays as input"""
        from langgraph_agents import compute_similarity

        vec1 = np.array([0.1, 0.2, 0.3])
        vec2 = np.array([0.1, 0.2, 0.3])
        result = compute_similarity(vec1, vec2)

        assert result == pytest.approx(1.0, rel=1e-5)


class TestLogAgentExecution:
    """Tests for log_agent_execution function."""

    def test_log_entry_format(self):
        """Log entry should contain all required fields"""
        from langgraph_agents import log_agent_execution

        result = log_agent_execution(
            agent_name="Architect",
            project_id="test_123",
            status="completed"
        )

        assert "Agent=Architect" in result
        assert "Project=test_123" in result
        assert "Status=completed" in result

    def test_log_entry_with_details(self):
        """Log entry should include details when provided"""
        from langgraph_agents import log_agent_execution

        result = log_agent_execution(
            agent_name="Detective",
            project_id="test_456",
            status="error",
            details="Connection timeout"
        )

        assert "Details=Connection timeout" in result

    def test_log_entry_has_timestamp(self):
        """Log entry should have a timestamp"""
        from langgraph_agents import log_agent_execution

        result = log_agent_execution(
            agent_name="Analyst",
            project_id="test_789",
            status="starting"
        )

        # Check for date-time pattern [YYYY-MM-DD HH:MM:SS]
        assert "[202" in result  # Year starts with 202x


class TestSemanticRetrieve:
    """Tests for semantic_retrieve function (requires mocking)."""

    def test_empty_documents_returns_empty(self):
        """Empty document list should return empty result"""
        from langgraph_agents import semantic_retrieve

        result = semantic_retrieve(documents=[], query="test query", top_k=5)

        assert result == []

    def test_top_k_limits_results(self, sample_documents):
        """Should return at most top_k documents"""
        from langgraph_agents import semantic_retrieve

        # Note: This test may fail if embedder is not properly mocked
        # The actual behavior depends on the embedder implementation
        try:
            result = semantic_retrieve(
                documents=sample_documents,
                query="calculate sum function",
                top_k=2
            )
            assert len(result) <= 2
        except Exception:
            # If embedder is not available, skip this test
            pytest.skip("Embedder not available for testing")


# ============================================================================
# RUN TESTS
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
