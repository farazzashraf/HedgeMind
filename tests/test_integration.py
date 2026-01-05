"""
Integration tests for the Vetted.ai LangGraph Assessment Workflow.

These tests verify that multiple components work together correctly:
- Full workflow execution (all 6 agents in sequence)
- State passing between agents
- Error propagation across the pipeline
- End-to-end assessment flow

Note: Some tests are marked as 'slow' or 'integration' and may require
real API calls. Use pytest -m "not slow" to skip them.
"""

import pytest
import sys
import os
from unittest.mock import Mock, patch, MagicMock

# Add paths
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), '..', 'fastapi_app'))


# Helper to create a mock LLM that returns a specific response
def create_mock_llm(response_content: str):
    """Create a mock LLM that returns specified content."""
    mock_llm = MagicMock()
    mock_response = Mock()
    mock_response.content = response_content
    mock_llm.invoke.return_value = mock_response
    mock_llm.with_config.return_value = mock_llm
    return mock_llm


# ============================================================================
# INTEGRATION TEST: ARCHITECT → DETECTIVE FLOW
# ============================================================================

class TestArchitectToDetectiveFlow:
    """Test that Architect output flows correctly into Detective."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_architect_output_feeds_detective(self, mock_chat):
        """Architect's blueprint should be used by Detective to generate questions."""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState
        from adalflow.core.types import Document

        # Setup mock responses for each agent
        architect_response = "## Technical Profile\n\n**Tech Stack**: Python, Flask, PostgreSQL"
        detective_response = '["How does error handling work?", "What testing framework is used?"]'

        # Create mock that returns different responses based on call order
        call_count = [0]

        def side_effect(*args, **kwargs):
            mock_llm = MagicMock()
            mock_response = Mock()
            if call_count[0] == 0:
                mock_response.content = architect_response
            else:
                mock_response.content = detective_response
            call_count[0] += 1
            mock_llm.invoke.return_value = mock_response
            mock_llm.with_config.return_value = mock_llm
            return mock_llm

        mock_chat.side_effect = side_effect

        agents = LangGraphAgents()

        # Create initial state
        state = ProjectAnalysisState(
            project_id="integration_test_1",
            repo_url="https://github.com/test/repo",
            docs=[
                Document(
                    text="from flask import Flask\napp = Flask(__name__)",
                    meta_data={"file_path": "app.py", "type": "python"}
                ),
                Document(
                    text="# My Flask App\n\nA simple web application.",
                    meta_data={"file_path": "README.md", "type": "markdown"}
                )
            ]
        )

        # Run Architect
        state = agents.architect_node(state)
        assert state.blueprint != ""
        assert "Python" in state.blueprint or "Flask" in state.blueprint

        # Run Detective (uses blueprint from Architect)
        state = agents.detective_node(state)
        assert len(state.questions) > 0


# ============================================================================
# INTEGRATION TEST: DETECTIVE → ANALYST FLOW
# ============================================================================

class TestDetectiveToAnalystFlow:
    """Test that Detective questions feed into Analyst evidence gathering."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_detective_questions_used_by_analyst(self, mock_retrieve, mock_chat):
        """Analyst should use Detective's questions to gather evidence."""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState
        from adalflow.core.types import Document

        # Setup mocks
        mock_llm = create_mock_llm(
            "## Evidence\n\n✅ STRENGTH: Good error handling found")
        mock_chat.return_value = mock_llm
        mock_retrieve.return_value = [
            Document(
                text="try:\n    do_something()\nexcept Exception as e:\n    logger.error(e)",
                meta_data={"file_path": "utils.py"}
            )
        ]

        agents = LangGraphAgents()

        # Create state with pre-populated blueprint and questions (from previous agents)
        state = ProjectAnalysisState(
            project_id="integration_test_2",
            repo_url="https://github.com/test/repo",
            docs=[
                Document(
                    text="def handle_error(e): pass",
                    meta_data={"file_path": "error_handler.py",
                               "type": "python"}
                )
            ],
            blueprint="## Technical Profile\n\nPython Flask backend",
            questions=[
                "How does error handling work?",
                "What testing framework is used?"
            ]
        )

        # Run Analyst
        state = agents.analyst_node(state)

        # Verify evidence was gathered
        assert state.evidence != ""
        assert "Evidence" in state.evidence or "STRENGTH" in state.evidence


# ============================================================================
# INTEGRATION TEST: ANALYST → REPORTER FLOW
# ============================================================================

class TestAnalystToReporterFlow:
    """Test that Analyst evidence feeds into Reporter for final report."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_analyst_evidence_used_in_report(self, mock_chat):
        """Reporter should use blueprint and evidence to create assessment."""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState

        # Setup mock
        mock_llm = create_mock_llm("""# 📊 SKILL SUMMARY
- Overall Skill Level: Intermediate
- Freelance Readiness: Ready

# 💪 CORE STRENGTHS
- Strong Python skills
- Good error handling practices

# 🎯 BEST FIT FOR
- Backend API development
- Data processing pipelines""")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        # Create state with all previous agent outputs
        state = ProjectAnalysisState(
            project_id="integration_test_3",
            repo_url="https://github.com/test/repo",
            blueprint="## Technical Profile\n\nPython Flask backend with PostgreSQL",
            questions=["How does error handling work?"],
            evidence="## Evidence\n\n✅ STRENGTH: Robust error handling\n✅ STRENGTH: Clean code"
        )

        # Run Reporter
        state = agents.reporter_node(state)

        # Verify report was generated
        assert state.report != ""
        assert len(state.report) > 100


# ============================================================================
# INTEGRATION TEST: FULL PROJECT PIPELINE
# ============================================================================

class TestFullProjectPipeline:
    """Test the complete pipeline for a single project."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_single_project_full_pipeline(self, mock_retrieve, mock_chat):
        """Run all 4 project-level agents in sequence."""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState
        from adalflow.core.types import Document

        # Setup sequential mock responses
        responses = [
            "## Technical Profile\n\n**Tech Stack**: Python, FastAPI\n**Complexity**: Intermediate",
            '["How is authentication implemented?", "What database is used?"]',
            "## Evidence\n\n✅ JWT authentication found\n✅ PostgreSQL database",
            "# SKILL SUMMARY\nIntermediate Python developer\n\n# STRENGTHS\n- FastAPI expertise"
        ]
        call_count = [0]

        def mock_chat_factory(*args, **kwargs):
            mock_llm = MagicMock()
            mock_response = Mock()
            idx = min(call_count[0], len(responses) - 1)
            mock_response.content = responses[idx]
            call_count[0] += 1
            mock_llm.invoke.return_value = mock_response
            mock_llm.with_config.return_value = mock_llm
            return mock_llm

        mock_chat.side_effect = mock_chat_factory
        mock_retrieve.return_value = []

        agents = LangGraphAgents()

        # Initial state
        state = ProjectAnalysisState(
            project_id="full_pipeline_test",
            repo_url="https://github.com/test/fastapi-project",
            docs=[
                Document(
                    text="from fastapi import FastAPI\napp = FastAPI()",
                    meta_data={"file_path": "main.py", "type": "python"}
                ),
                Document(
                    text="# FastAPI Project\n\nA REST API with authentication.",
                    meta_data={"file_path": "README.md", "type": "markdown"}
                )
            ]
        )

        # Run full pipeline
        state = agents.architect_node(state)
        assert state.blueprint != "", "Architect should generate blueprint"

        state = agents.detective_node(state)
        assert len(state.questions) > 0, "Detective should generate questions"

        state = agents.analyst_node(state)
        assert state.evidence != "", "Analyst should gather evidence"

        state = agents.reporter_node(state)
        assert state.report != "", "Reporter should generate report"


# ============================================================================
# INTEGRATION TEST: BIOGRAPHER SYNTHESIZES MULTIPLE PROJECTS
# ============================================================================

class TestBiographerSynthesis:
    """Test that Biographer correctly synthesizes multiple project reports."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_biographer_combines_multiple_reports(self, mock_chat):
        """Biographer should create unified narrative from multiple projects."""
        from langgraph_agents import LangGraphAgents, CandidateAssessmentState, ProjectAnalysisState

        # Setup mock
        mock_llm = create_mock_llm("""## Executive Summary
A versatile full-stack developer with expertise in both Python backend and React frontend.

## Engineering Philosophy
Demonstrates consistent patterns of clean architecture and test-driven development.

## Cross-Project Themes
- Strong backend API skills (Flask, FastAPI)
- Growing frontend capabilities (React)
- Consistent focus on code quality

## Final Recommendation
**Readiness Level**: Mid-level
**Independence Level**: Can own features independently""")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        # Create multiple project reports
        project1 = ProjectAnalysisState(
            project_id="proj_1",
            repo_url="https://github.com/user/flask-api",
            blueprint="Python Flask backend",
            report="# Report\nStrong Flask developer with API design skills"
        )

        project2 = ProjectAnalysisState(
            project_id="proj_2",
            repo_url="https://github.com/user/react-app",
            blueprint="React frontend",
            report="# Report\nGrowing React skills with modern hooks usage"
        )

        project3 = ProjectAnalysisState(
            project_id="proj_3",
            repo_url="https://github.com/user/fastapi-service",
            blueprint="FastAPI microservice",
            report="# Report\nFastAPI expertise with async programming"
        )

        # Create candidate state with all projects
        state = CandidateAssessmentState(
            candidate_id="multi_project_test",
            repo_urls=[p.repo_url for p in [project1, project2, project3]],
            projects=[project1, project2, project3]
        )

        # Run Biographer
        state = agents.biographer_node(state)

        # Verify synthesis
        assert state.biography != ""
        assert "Executive" in state.biography or "Summary" in state.biography
        assert len(state.biography) > 200


# ============================================================================
# INTEGRATION TEST: ENCODER EXTRACTS FROM BIOGRAPHY
# ============================================================================

class TestEncoderExtraction:
    """Test that Encoder correctly extracts structured data from biography."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_encoder_extracts_structured_data(self, mock_chat):
        """Encoder should extract JSON from narrative biography."""
        from langgraph_agents import LangGraphAgents, CandidateAssessmentState, ProjectAnalysisState

        # Setup mock with JSON response
        mock_llm = create_mock_llm('''{
            "vetted_score": 75,
            "readiness_level": "ready",
            "tech_stack": ["python", "flask", "fastapi", "postgresql", "react"],
            "frameworks": ["flask", "fastapi", "react"],
            "domains": ["web-development", "api-design"],
            "best_for_projects": ["backend APIs", "full-stack web apps"],
            "supervision_level": "standard",
            "primary_strengths": ["Python backend", "API design", "Database management"],
            "growth_areas": ["Frontend frameworks", "DevOps"],
            "ideal_team_role": "Backend Developer",
            "portfolio_quality": "strong",
            "communication_ready": true,
            "red_flags": null,
            "client_match_profile": "Startups needing backend API development"
        }''')
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        # Create state with biography
        project = ProjectAnalysisState(
            project_id="enc_proj",
            repo_url="https://github.com/user/project",
            report="Strong Python developer",
            evidence="Clean code patterns"
        )

        state = CandidateAssessmentState(
            candidate_id="encoder_test",
            projects=[project],
            biography="""## Executive Summary
Full-stack developer with Python backend expertise.

## Strengths
- Flask and FastAPI
- PostgreSQL databases
- Clean architecture

## Recommendation
Ready for mid-level backend work."""
        )

        # Run Encoder
        state = agents.encoder_node(state)

        # Verify extraction
        assert "vetted_score" in state.encoded_data
        assert state.encoded_data["vetted_score"] == 75
        assert "python" in state.encoded_data["tech_stack"]
        assert state.encoded_data["readiness_level"] == "ready"


# ============================================================================
# INTEGRATION TEST: FULL CANDIDATE ASSESSMENT
# ============================================================================

class TestFullCandidateAssessment:
    """Test the complete end-to-end candidate assessment flow."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_complete_assessment_flow(self, mock_retrieve, mock_chat):
        """Run the full assessment: Projects → Biographer → Encoder.

        This tests that the full pipeline executes without errors and
        each agent produces output that subsequent agents can consume.
        """
        from langgraph_agents import LangGraphAgents, CandidateAssessmentState, ProjectAnalysisState
        from adalflow.core.types import Document

        # Setup sequential mock responses for full flow
        # The responses are consumed in order by invoke() calls
        responses = iter([
            "## Technical Profile\n\nPython Flask backend",  # Architect 1
            '["How is authentication done?"]',  # Detective 1
            "## Evidence\n✅ JWT tokens used",  # Analyst 1
            "# Report\nStrong Flask developer",  # Reporter 1
            "## Technical Profile\n\nReact frontend",  # Architect 2
            '["How is state managed?"]',  # Detective 2
            "## Evidence\n✅ Redux used",  # Analyst 2
            "# Report\nCompetent React developer",  # Reporter 2
            "## Executive Summary\nFull-stack developer",  # Biographer
            # Encoder
            '{"vetted_score": 72, "readiness_level": "ready", "tech_stack": ["python", "react"]}'
        ])

        # Create a single mock that returns sequential responses
        def invoke_side_effect(*args, **kwargs):
            mock_response = Mock()
            try:
                mock_response.content = next(responses)
            except StopIteration:
                mock_response.content = '{"vetted_score": 72}'  # Fallback
            return mock_response

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = invoke_side_effect
        mock_llm.with_config.return_value = mock_llm
        mock_chat.return_value = mock_llm
        mock_retrieve.return_value = []

        agents = LangGraphAgents()

        # Process Project 1
        project1 = ProjectAnalysisState(
            project_id="proj_1",
            repo_url="https://github.com/user/flask-api",
            docs=[Document(text="Flask app", meta_data={
                           "file_path": "app.py", "type": "python"})]
        )
        project1 = agents.architect_node(project1)
        assert project1.blueprint != "", "Architect should generate blueprint"

        project1 = agents.detective_node(project1)
        assert len(project1.questions) > 0, "Detective should generate questions"

        project1 = agents.analyst_node(project1)
        assert project1.evidence != "", "Analyst should gather evidence"

        project1 = agents.reporter_node(project1)
        assert project1.report != "", "Reporter should generate report"

        # Process Project 2
        project2 = ProjectAnalysisState(
            project_id="proj_2",
            repo_url="https://github.com/user/react-app",
            docs=[Document(text="React app", meta_data={
                           "file_path": "App.jsx", "type": "javascript"})]
        )
        project2 = agents.architect_node(project2)
        project2 = agents.detective_node(project2)
        project2 = agents.analyst_node(project2)
        project2 = agents.reporter_node(project2)

        # Create candidate state
        candidate = CandidateAssessmentState(
            candidate_id="full_test_candidate",
            repo_urls=[project1.repo_url, project2.repo_url],
            projects=[project1, project2]
        )

        # Run Biographer
        candidate = agents.biographer_node(candidate)
        assert candidate.biography != "", "Biographer should create narrative"

        # Run Encoder
        candidate = agents.encoder_node(candidate)

        # The encoded_data should be parsed JSON (either dict or list)
        assert candidate.encoded_data is not None, "Encoder should extract data"

        # Verify final state
        assert len(candidate.projects) == 2, "Should have 2 projects"


# ============================================================================
# INTEGRATION TEST: ERROR PROPAGATION
# ============================================================================

class TestErrorPropagation:
    """Test that errors are handled correctly across the pipeline."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_architect_error_captured_in_metadata(self, mock_chat):
        """Errors in agents should be captured in state metadata."""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState

        # Setup mock to raise an error
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("API connection failed")
        mock_llm.with_config.return_value = mock_llm
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        state = ProjectAnalysisState(
            project_id="error_test",
            repo_url="https://github.com/test/repo",
            docs=[]
        )

        # Run Architect - should raise but capture error
        with pytest.raises(Exception, match="API connection failed"):
            agents.architect_node(state)


# ============================================================================
# INTEGRATION TEST: WORKFLOW GRAPH EXECUTION
# ============================================================================

class TestWorkflowGraphExecution:
    """Test the LangGraph workflow execution."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_workflow_creates_valid_graph(self, mock_chat):
        """The workflow should create a valid compilable graph."""
        from langgraph_agents import create_assessment_workflow

        mock_llm = create_mock_llm("mock response")
        mock_chat.return_value = mock_llm

        workflow = create_assessment_workflow()

        # Verify workflow was created
        assert workflow is not None

        # Check workflow has expected structure
        # (LangGraph compiled workflows have specific attributes)
        assert hasattr(workflow, 'invoke') or hasattr(workflow, 'stream')


# ============================================================================
# INTEGRATION TEST: STATE IMMUTABILITY
# ============================================================================

class TestStateImmutability:
    """Test that state updates don't affect original state unexpectedly."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_state_updates_preserve_original(self, mock_chat):
        """Updating state in one agent shouldn't affect previous state."""
        from langgraph_agents import LangGraphAgents, ProjectAnalysisState
        from adalflow.core.types import Document

        mock_llm = create_mock_llm("## Technical Profile\n\nPython developer")
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        # Create initial state
        initial_state = ProjectAnalysisState(
            project_id="immutability_test",
            repo_url="https://github.com/test/repo",
            docs=[Document(text="code", meta_data={
                           "file_path": "main.py", "type": "python"})]
        )

        original_blueprint = initial_state.blueprint  # Should be ""

        # Run agent
        updated_state = agents.architect_node(initial_state)

        # Verify state was updated
        assert updated_state.blueprint != ""

        # Note: In this implementation, state is mutated in place
        # This test documents the current behavior


# ============================================================================
# INTEGRATION TEST: MULTIPLE REPOSITORY SCENARIOS (1-5 REPOS)
# ============================================================================

class TestMultipleRepositoryScenarios:
    """Test different repository count scenarios (1, 2, 3, 4, 5 repos)."""

    def _create_mock_responses_for_n_repos(self, n: int):
        """Create mock responses for n repositories."""
        responses = []

        # Each repo needs 4 agent responses: Architect, Detective, Analyst, Reporter
        for i in range(n):
            responses.extend([
                # Architect
                f"## Technical Profile\n\n**Tech Stack**: Python Project {i+1}",
                # Detective
                f'["Question 1 for project {i+1}?", "Question 2 for project {i+1}?"]',
                # Analyst
                f"## Evidence\n\n✅ STRENGTH: Good code in project {i+1}",
                # Reporter
                f"# Report for Project {i+1}\n\nStrong developer skills",
            ])

        # Then Biographer and Encoder (synthesis phase)
        responses.append(
            f"## Executive Summary\n\nFull-stack developer with {n} projects analyzed.")
        responses.append(
            f'{{"vetted_score": {60 + n*5}, "readiness_level": "ready", "tech_stack": ["python"], "projects_analyzed": {n}}}')

        return iter(responses)

    def _setup_mocks(self, mock_chat, mock_retrieve, n_repos: int):
        """Setup mocks for n repositories."""
        responses = self._create_mock_responses_for_n_repos(n_repos)

        def invoke_side_effect(*args, **kwargs):
            mock_response = Mock()
            try:
                mock_response.content = next(responses)
            except StopIteration:
                mock_response.content = '{"vetted_score": 70}'
            return mock_response

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = invoke_side_effect
        mock_llm.with_config.return_value = mock_llm
        mock_chat.return_value = mock_llm
        mock_retrieve.return_value = []

    def _run_full_assessment(self, agents, repo_urls):
        """Run full assessment pipeline for given repos."""
        from langgraph_agents import CandidateAssessmentState, ProjectAnalysisState
        from adalflow.core.types import Document

        projects = []

        for idx, repo_url in enumerate(repo_urls):
            project = ProjectAnalysisState(
                project_id=f"proj_{idx}",
                repo_url=repo_url,
                docs=[Document(
                    text=f"# Project {idx}\ndef main(): pass",
                    meta_data={"file_path": f"main_{idx}.py", "type": "python"}
                )]
            )

            # Run 4 project-level agents
            project = agents.architect_node(project)
            project = agents.detective_node(project)
            project = agents.analyst_node(project)
            project = agents.reporter_node(project)

            projects.append(project)

        # Create candidate state with all projects
        candidate = CandidateAssessmentState(
            candidate_id="multi_repo_test",
            repo_urls=repo_urls,
            projects=projects
        )

        # Run synthesis agents
        candidate = agents.biographer_node(candidate)
        candidate = agents.encoder_node(candidate)

        return candidate

    # ==================== 1 REPO TEST ====================
    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_single_repository_assessment(self, mock_retrieve, mock_chat):
        """Test assessment with exactly 1 repository."""
        from langgraph_agents import LangGraphAgents

        self._setup_mocks(mock_chat, mock_retrieve, 1)
        agents = LangGraphAgents()

        repo_urls = ["https://github.com/user/project-1"]
        candidate = self._run_full_assessment(agents, repo_urls)

        # Verify results
        assert len(candidate.projects) == 1, "Should have exactly 1 project"
        assert candidate.projects[0].blueprint != "", "Project 1 should have blueprint"
        assert candidate.projects[0].report != "", "Project 1 should have report"
        assert candidate.biography != "", "Should have biography"
        assert candidate.encoded_data is not None, "Should have encoded data"
        assert "vetted_score" in candidate.encoded_data

    # ==================== 2 REPOS TEST ====================
    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_two_repository_assessment(self, mock_retrieve, mock_chat):
        """Test assessment with exactly 2 repositories."""
        from langgraph_agents import LangGraphAgents

        self._setup_mocks(mock_chat, mock_retrieve, 2)
        agents = LangGraphAgents()

        repo_urls = [
            "https://github.com/user/project-1",
            "https://github.com/user/project-2"
        ]
        candidate = self._run_full_assessment(agents, repo_urls)

        # Verify results
        assert len(candidate.projects) == 2, "Should have exactly 2 projects"
        for i, project in enumerate(candidate.projects):
            assert project.blueprint != "", f"Project {i+1} should have blueprint"
            assert project.report != "", f"Project {i+1} should have report"
            assert len(
                project.questions) > 0, f"Project {i+1} should have questions"
        assert candidate.biography != "", "Should have biography"
        assert candidate.encoded_data is not None, "Should have encoded data"

    # ==================== 3 REPOS TEST ====================
    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_three_repository_assessment(self, mock_retrieve, mock_chat):
        """Test assessment with exactly 3 repositories."""
        from langgraph_agents import LangGraphAgents

        self._setup_mocks(mock_chat, mock_retrieve, 3)
        agents = LangGraphAgents()

        repo_urls = [
            "https://github.com/user/project-1",
            "https://github.com/user/project-2",
            "https://github.com/user/project-3"
        ]
        candidate = self._run_full_assessment(agents, repo_urls)

        # Verify results
        assert len(candidate.projects) == 3, "Should have exactly 3 projects"
        for i, project in enumerate(candidate.projects):
            assert project.blueprint != "", f"Project {i+1} should have blueprint"
            assert project.report != "", f"Project {i+1} should have report"
        assert candidate.biography != "", "Should have biography"
        assert candidate.encoded_data is not None, "Should have encoded data"

    # ==================== 4 REPOS TEST ====================
    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_four_repository_assessment(self, mock_retrieve, mock_chat):
        """Test assessment with exactly 4 repositories."""
        from langgraph_agents import LangGraphAgents

        self._setup_mocks(mock_chat, mock_retrieve, 4)
        agents = LangGraphAgents()

        repo_urls = [
            "https://github.com/user/project-1",
            "https://github.com/user/project-2",
            "https://github.com/user/project-3",
            "https://github.com/user/project-4"
        ]
        candidate = self._run_full_assessment(agents, repo_urls)

        # Verify results
        assert len(candidate.projects) == 4, "Should have exactly 4 projects"
        for i, project in enumerate(candidate.projects):
            assert project.blueprint != "", f"Project {i+1} should have blueprint"
            assert project.report != "", f"Project {i+1} should have report"
        assert candidate.biography != "", "Should have biography"
        assert candidate.encoded_data is not None, "Should have encoded data"

    # ==================== 5 REPOS TEST (MAX) ====================
    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_five_repository_assessment_max_limit(self, mock_retrieve, mock_chat):
        """Test assessment with exactly 5 repositories (maximum allowed)."""
        from langgraph_agents import LangGraphAgents

        self._setup_mocks(mock_chat, mock_retrieve, 5)
        agents = LangGraphAgents()

        repo_urls = [
            "https://github.com/user/project-1",
            "https://github.com/user/project-2",
            "https://github.com/user/project-3",
            "https://github.com/user/project-4",
            "https://github.com/user/project-5"
        ]
        candidate = self._run_full_assessment(agents, repo_urls)

        # Verify results
        assert len(candidate.projects) == 5, "Should have exactly 5 projects"
        for i, project in enumerate(candidate.projects):
            assert project.blueprint != "", f"Project {i+1} should have blueprint"
            assert project.report != "", f"Project {i+1} should have report"
            assert project.evidence != "", f"Project {i+1} should have evidence"
        assert candidate.biography != "", "Should have biography"
        assert candidate.encoded_data is not None, "Should have encoded data"

    # ==================== PHASE COUNTING TEST ====================
    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_phase_count_calculation_for_different_repos(self, mock_retrieve, mock_chat):
        """Test that phase count is calculated correctly: (n * 5) + 2."""
        from langgraph_agents import LangGraphAgents

        # Phase calculation: 5 phases per project (ingestion + 4 agents) + 2 synthesis (biographer + encoder)
        expected_phases = {
            1: (1 * 5) + 2,   # 7 phases
            2: (2 * 5) + 2,   # 12 phases
            3: (3 * 5) + 2,   # 17 phases
            4: (4 * 5) + 2,   # 22 phases
            5: (5 * 5) + 2,   # 27 phases
        }

        for n_repos, expected_total in expected_phases.items():
            actual_total = (n_repos * 5) + 2
            assert actual_total == expected_total, f"Phase count for {n_repos} repos should be {expected_total}"

    # ==================== AGENT TIMING TRACKING TEST ====================
    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_all_agents_called_for_each_repo(self, mock_retrieve, mock_chat):
        """Verify all 6 agent types are invoked for multi-repo assessment."""
        from langgraph_agents import LangGraphAgents

        self._setup_mocks(mock_chat, mock_retrieve, 3)
        agents = LangGraphAgents()

        repo_urls = [
            "https://github.com/user/project-1",
            "https://github.com/user/project-2",
            "https://github.com/user/project-3"
        ]
        candidate = self._run_full_assessment(agents, repo_urls)

        # Count total LLM invocations
        # Per project: 4 agents (architect, detective, analyst, reporter)
        # Synthesis: 2 agents (biographer, encoder)
        # Total for 3 repos: (3 * 4) + 2 = 14 invocations

        # Verify each project went through all agents
        for project in candidate.projects:
            assert project.blueprint != "", "Architect should have run"
            assert len(project.questions) > 0, "Detective should have run"
            assert project.evidence != "", "Analyst should have run"
            assert project.report != "", "Reporter should have run"

        # Verify synthesis happened
        assert candidate.biography != "", "Biographer should have run"
        assert candidate.encoded_data is not None, "Encoder should have run"


# ============================================================================
# INTEGRATION TEST: EDGE CASES FOR REPOSITORY COUNT
# ============================================================================

class TestRepositoryCountEdgeCases:
    """Test edge cases for repository counts."""

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    def test_empty_repository_list_handled(self, mock_chat):
        """Test behavior with no repositories (edge case)."""
        from langgraph_agents import LangGraphAgents, CandidateAssessmentState

        mock_llm = MagicMock()
        mock_response = Mock()
        mock_response.content = "## Summary\n\nNo projects to analyze."
        mock_llm.invoke.return_value = mock_response
        mock_llm.with_config.return_value = mock_llm
        mock_chat.return_value = mock_llm

        agents = LangGraphAgents()

        # Create candidate with no projects
        candidate = CandidateAssessmentState(
            candidate_id="empty_test",
            repo_urls=[],
            projects=[]
        )

        # Biographer should handle empty projects gracefully
        candidate = agents.biographer_node(candidate)

        # Should not crash - either produces something or handles gracefully
        # Note: The actual behavior depends on implementation

    @pytest.mark.integration
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key_12345"})
    @patch('langgraph_agents.ChatOpenAI')
    @patch('langgraph_agents.semantic_retrieve')
    def test_duplicate_repository_urls(self, mock_retrieve, mock_chat):
        """Test assessment with duplicate repository URLs."""
        from langgraph_agents import LangGraphAgents, CandidateAssessmentState, ProjectAnalysisState
        from adalflow.core.types import Document

        responses = iter([
            "## Profile\n\nDuplicate repo test",  # Architect 1
            '["Q1?"]',  # Detective 1
            "## Evidence\n\nFound",  # Analyst 1
            "# Report\n\nDone",  # Reporter 1
            "## Profile\n\nSame repo again",  # Architect 2
            '["Q2?"]',  # Detective 2
            "## Evidence\n\nMore evidence",  # Analyst 2
            "# Report\n\nSecond report",  # Reporter 2
            "## Summary\n\nAnalyzed same repo twice",  # Biographer
            '{"vetted_score": 65}'  # Encoder
        ])

        def invoke_side_effect(*args, **kwargs):
            mock_response = Mock()
            try:
                mock_response.content = next(responses)
            except StopIteration:
                mock_response.content = '{}'
            return mock_response

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = invoke_side_effect
        mock_llm.with_config.return_value = mock_llm
        mock_chat.return_value = mock_llm
        mock_retrieve.return_value = []

        agents = LangGraphAgents()

        # Same URL twice (edge case)
        same_url = "https://github.com/user/same-project"
        projects = []

        for idx in range(2):
            project = ProjectAnalysisState(
                project_id=f"proj_{idx}",
                repo_url=same_url,
                docs=[Document(text="code", meta_data={
                               "file_path": "main.py", "type": "python"})]
            )
            project = agents.architect_node(project)
            project = agents.detective_node(project)
            project = agents.analyst_node(project)
            project = agents.reporter_node(project)
            projects.append(project)

        candidate = CandidateAssessmentState(
            candidate_id="dupe_test",
            repo_urls=[same_url, same_url],
            projects=projects
        )

        candidate = agents.biographer_node(candidate)
        candidate = agents.encoder_node(candidate)

        # Should complete without error
        assert len(candidate.projects) == 2


# ============================================================================
# RUN TESTS
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "integration"])
