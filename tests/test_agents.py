"""
Unit tests for Agent nodes in langgraph_agents.py
Tests for LangGraphAgents class and its 6 agent nodes:
1. Architect - Technical blueprint creation
2. Detective - Question generation
3. Analyst - Evidence gathering
4. Reporter - Report generation
5. Biographer - Professional narrative synthesis
6. Encoder - Structured data extraction
"""

import pytest
import sys
import os
from unittest.mock import Mock, patch, MagicMock, PropertyMock

# Add paths
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), '..', 'fastapi_app'))


# Helper to create a mock LLM that returns a specific response
def create_mock_llm(response_content: str):
    """Create a mock LLM that returns specified content."""
    mock_llm = MagicMock()
    mock_response = Mock()
    mock_response.content = response_content

    # Handle the with_config chain
    mock_llm.invoke.return_value = mock_response
    mock_llm.with_config.return_value = mock_llm

    return mock_llm


# ============================================================================
# TEST: LangGraphAgents CLASS INITIALIZATION
# ============================================================================

class TestLangGraphAgentsInit:
    """Tests for LangGraphAgents initialization."""

    def test_init_without_api_key_raises_error(self):
        """Should raise ValueError if OPENROUTER_API_KEY is missing"""
        from langgraph_agents import LangGraphAgents

        with patch.dict(os.environ, {}, clear=True):
            # Remove the API key
            with patch.object(os, 'getenv', return_value=None):
                with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
                    LangGraphAgents()

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    def test_init_with_api_key_succeeds(self):
        """Should initialize successfully with API key"""
        from langgraph_agents import LangGraphAgents

        agents = LangGraphAgents()

        assert agents.openrouter_key == "test_key_12345"
        assert agents.llm_primary is not None
        assert agents.llm_reasoning is not None

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    def test_model_configuration(self):
        """Should have correct model names configured"""
        from langgraph_agents import LangGraphAgents

        agents = LangGraphAgents()

        assert "gpt" in agents.model.lower() or "openai" in agents.model.lower()
        assert agents.reasoning_model is not None
        assert agents.fallback_model is not None


# ============================================================================
# TEST: _get_llm METHOD
# ============================================================================

class TestGetLLM:
    """Tests for _get_llm method."""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    def test_get_primary_llm(self):
        """Should return primary LLM for default agent type"""
        from langgraph_agents import LangGraphAgents

        agents = LangGraphAgents()
        llm = agents._get_llm(agent_type="primary")

        assert llm is not None

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    def test_get_reasoning_llm(self):
        """Should return reasoning LLM for reasoning agent type"""
        from langgraph_agents import LangGraphAgents

        agents = LangGraphAgents()
        llm = agents._get_llm(agent_type="reasoning")

        assert llm is not None

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    def test_get_fallback_llm(self):
        """Should return fallback LLM"""
        from langgraph_agents import LangGraphAgents

        agents = LangGraphAgents()
        llm = agents._get_llm(agent_type="fallback")

        assert llm is not None


# ============================================================================
# TEST: ARCHITECT NODE
# ============================================================================

class TestArchitectNode:
    """Tests for architect_node method."""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_architect_requires_state_with_docs(self, mock_chat):
        """Architect should work with a state containing documents"""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState
        from adalflow.core.types import Document

        # Setup mock
        mock_llm = create_mock_llm(
            "## Technical Profile\n\n**Tech Stack**: Python")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        state = ProjectAnalysisState(
            project_id="test_arch_1",
            repo_url="https://github.com/test/repo",
            docs=[
                Document(
                    text="def main(): pass",
                    meta_data={"file_path": "main.py", "type": "python"}
                )
            ]
        )

        result = agents.architect_node(state)

        assert result.blueprint != ""
        assert "Python" in result.blueprint or "Technical" in result.blueprint

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_architect_handles_empty_docs(self, mock_chat):
        """Architect should handle empty documents gracefully"""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState

        # Setup mock
        mock_llm = create_mock_llm("## Technical Profile\n\nNo README found")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        state = ProjectAnalysisState(
            project_id="test_arch_2",
            repo_url="https://github.com/test/empty-repo",
            docs=[]
        )

        result = agents.architect_node(state)

        assert result.blueprint != ""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_architect_includes_readme_content(self, mock_chat, sample_project_state):
        """Architect should process README content if present"""
        from langgraph_agents import LangGraphAgents

        # Setup mock
        mock_llm = create_mock_llm(
            "## Technical Profile\n\nFlask web application")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        result = agents.architect_node(sample_project_state)

        assert result.blueprint != ""


# ============================================================================
# TEST: DETECTIVE NODE
# ============================================================================

class TestDetectiveNode:
    """Tests for detective_node method."""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_detective_generates_questions(self, mock_chat):
        """Detective should generate assessment questions"""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState

        # Setup mock
        mock_llm = create_mock_llm(
            '["How does the candidate implement error handling?", "What testing strategy is used?"]')
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        state = ProjectAnalysisState(
            project_id="test_det_1",
            repo_url="https://github.com/test/repo",
            blueprint="## Technical Profile\n\nPython Flask backend with REST API"
        )

        result = agents.detective_node(state)

        assert len(result.questions) > 0
        assert isinstance(result.questions, list)

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_detective_handles_non_json_response(self, mock_chat):
        """Detective should handle non-JSON LLM response"""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState

        # Setup mock with non-JSON response
        mock_llm = create_mock_llm("Here are some questions about the project")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        state = ProjectAnalysisState(
            project_id="test_det_2",
            repo_url="https://github.com/test/repo",
            blueprint="## Technical Profile\n\nSimple script"
        )

        result = agents.detective_node(state)

        # Should still have questions (as fallback string)
        assert result.questions is not None

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_detective_parses_json_array(self, mock_chat):
        """Detective should correctly parse JSON array response"""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState

        # Setup mock
        mock_llm = create_mock_llm('''Here are the questions:
        ["Question 1?", "Question 2?", "Question 3?"]''')
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        state = ProjectAnalysisState(
            project_id="test_det_3",
            repo_url="https://github.com/test/repo",
            blueprint="## Technical Profile\n\nReact frontend"
        )

        result = agents.detective_node(state)

        assert len(result.questions) == 3


# ============================================================================
# TEST: ANALYST NODE
# ============================================================================

class TestAnalystNode:
    """Tests for analyst_node method."""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve', return_value=[])
    def test_analyst_gathers_evidence(self, mock_retrieve, mock_chat, sample_project_state):
        """Analyst should gather evidence for questions"""
        from langgraph_agents import LangGraphAgents

        # Setup mock
        mock_llm = create_mock_llm(
            "## Evidence\n\n✅ STRENGTH: Error handling found")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        # Set up state with blueprint and questions
        sample_project_state.blueprint = "## Profile\n\nFlask API"
        sample_project_state.questions = [
            "How is error handling implemented?",
            "What database is used?"
        ]

        result = agents.analyst_node(sample_project_state)

        assert result.evidence != ""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_analyst_tracks_files_used(self, mock_chat, sample_project_state):
        """Analyst should track which files were analyzed"""
        from langgraph_agents import LangGraphAgents
        from adalflow.core.types import Document

        # Setup mock
        mock_llm = create_mock_llm("Evidence gathered")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        sample_project_state.blueprint = "## Profile"
        sample_project_state.questions = ["Test question?"]

        # Create mock documents with file paths
        mock_docs = [
            Document(
                text="def test(): pass",
                meta_data={"file_path": "test.py"}
            )
        ]

        with patch('langgraph_agents.semantic_retrieve', return_value=mock_docs):
            result = agents.analyst_node(sample_project_state)

        # Files used should be tracked
        assert isinstance(result.files_used, set)


# ============================================================================
# TEST: REPORTER NODE
# ============================================================================

class TestReporterNode:
    """Tests for reporter_node method."""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_reporter_generates_report(self, mock_chat):
        """Reporter should generate a client-facing report"""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState

        # Setup mock
        mock_llm = create_mock_llm("""# 📊 SKILL SUMMARY
- Overall Skill Level: Intermediate
- Freelance Readiness: Ready

# 💪 CORE STRENGTHS
- Python expertise
- Clean code practices""")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        state = ProjectAnalysisState(
            project_id="test_rep_1",
            repo_url="https://github.com/test/repo",
            blueprint="## Technical Profile\n\nPython developer",
            evidence="## Evidence\n\n✅ Clean code structure"
        )

        result = agents.reporter_node(state)

        assert result.report != ""
        assert "SKILL" in result.report or "Strength" in result.report.lower()

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_reporter_includes_required_sections(self, mock_chat):
        """Reporter should include key assessment sections"""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState

        # Setup mock
        mock_llm = create_mock_llm("""# SKILL SUMMARY
Summary text

# CORE STRENGTHS
- Strength 1

# BEST FIT FOR
Project recommendations""")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        state = ProjectAnalysisState(
            project_id="test_rep_2",
            repo_url="https://github.com/test/repo",
            blueprint="Technical blueprint here",
            evidence="Evidence here"
        )

        result = agents.reporter_node(state)

        # Check report has content
        assert len(result.report) > 50


# ============================================================================
# TEST: BIOGRAPHER NODE
# ============================================================================

class TestBiographerNode:
    """Tests for biographer_node method."""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_biographer_synthesizes_multiple_projects(self, mock_chat):
        """Biographer should synthesize reports from multiple projects"""
        from langgraph_agents import LangGraphAgents, CandidateAssessmentState, ProjectAnalysisState

        # Setup mock
        mock_llm = create_mock_llm("""## Executive Summary
Full-stack developer with both frontend and backend experience.

## Engineering Philosophy
Prefers clean architecture and separation of concerns.""")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        # Create candidate with multiple project reports
        project1 = ProjectAnalysisState(
            project_id="proj_1",
            repo_url="https://github.com/user/project1",
            report="## Report 1\nFlask backend developer"
        )
        project2 = ProjectAnalysisState(
            project_id="proj_2",
            repo_url="https://github.com/user/project2",
            report="## Report 2\nReact frontend developer"
        )

        state = CandidateAssessmentState(
            candidate_id="bio_test_1",
            projects=[project1, project2]
        )

        result = agents.biographer_node(state)

        assert result.biography != ""
        assert "Executive" in result.biography or "Summary" in result.biography

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_biographer_handles_single_project(self, mock_chat):
        """Biographer should work with just one project"""
        from langgraph_agents import LangGraphAgents, CandidateAssessmentState, ProjectAnalysisState

        # Setup mock
        mock_llm = create_mock_llm(
            "## Executive Summary\nDeveloper with focused expertise.")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        project = ProjectAnalysisState(
            project_id="single_proj",
            repo_url="https://github.com/user/only-project",
            report="## Report\nSingle project analysis"
        )

        state = CandidateAssessmentState(
            candidate_id="bio_test_2",
            projects=[project]
        )

        result = agents.biographer_node(state)

        assert result.biography != ""


# ============================================================================
# TEST: ENCODER NODE
# ============================================================================

class TestEncoderNode:
    """Tests for encoder_node method."""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_encoder_extracts_json(self, mock_chat):
        """Encoder should extract structured JSON data"""
        from langgraph_agents import LangGraphAgents, CandidateAssessmentState, ProjectAnalysisState

        # Setup mock
        mock_llm = create_mock_llm('''{
            "vetted_score": 72,
            "readiness_level": "ready",
            "tech_stack": ["python", "flask", "postgresql"],
            "primary_strengths": ["backend development", "api design"],
            "supervision_level": "standard"
        }''')
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        project = ProjectAnalysisState(
            project_id="enc_proj",
            repo_url="https://github.com/user/project",
            report="Intermediate Python developer",
            evidence="Uses Flask and PostgreSQL"
        )

        state = CandidateAssessmentState(
            candidate_id="enc_test_1",
            projects=[project],
            biography="Full-stack developer with Python expertise"
        )

        result = agents.encoder_node(state)

        assert "vetted_score" in result.encoded_data
        assert result.encoded_data["vetted_score"] == 72

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_encoder_handles_invalid_json(self, mock_chat):
        """Encoder should handle invalid JSON gracefully"""
        from langgraph_agents import LangGraphAgents, CandidateAssessmentState, ProjectAnalysisState

        # Setup mock with invalid JSON
        mock_llm = create_mock_llm("This is not valid JSON {broken")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        project = ProjectAnalysisState(
            project_id="enc_proj_2",
            repo_url="https://github.com/user/project",
            report="Report",
            evidence="Evidence"
        )

        state = CandidateAssessmentState(
            candidate_id="enc_test_2",
            projects=[project],
            biography="Biography"
        )

        result = agents.encoder_node(state)

        # Should have error info instead of crashing
        assert "error" in result.encoded_data

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_encoder_cleans_markdown_code_blocks(self, mock_chat):
        """Encoder should clean markdown code blocks from response"""
        from langgraph_agents import LangGraphAgents, CandidateAssessmentState, ProjectAnalysisState

        # Setup mock with markdown code blocks
        mock_llm = create_mock_llm('''```json
{
    "vetted_score": 85,
    "readiness_level": "ready"
}
```''')
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        project = ProjectAnalysisState(
            project_id="enc_proj_3",
            repo_url="https://github.com/user/project",
            report="Report",
            evidence="Evidence"
        )

        state = CandidateAssessmentState(
            candidate_id="enc_test_3",
            projects=[project],
            biography="Biography"
        )

        result = agents.encoder_node(state)

        assert result.encoded_data["vetted_score"] == 85


# ============================================================================
# TEST: WORKFLOW CREATION
# ============================================================================

class TestWorkflowCreation:
    """Tests for workflow creation functions."""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_create_assessment_workflow(self, mock_chat):
        """Should create a compiled workflow"""
        from langgraph_agents import create_assessment_workflow

        mock_llm = create_mock_llm("mock")
        mock_chat.return_value = mock_llm

        workflow = create_assessment_workflow()

        assert workflow is not None

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_get_assessment_workflow(self, mock_chat):
        """Should return a workflow instance"""
        from langgraph_agents import get_assessment_workflow

        mock_llm = create_mock_llm("mock")
        mock_chat.return_value = mock_llm

        workflow = get_assessment_workflow()

        assert workflow is not None


# ============================================================================
# RUN TESTS
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
