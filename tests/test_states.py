"""
Unit tests for State classes in langgraph_agents.py
Tests for ProjectAnalysisState and CandidateAssessmentState
"""

import pytest
import sys
import os

# Add paths
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), '..', 'fastapi_app'))


class TestProjectAnalysisState:
    """Tests for ProjectAnalysisState class."""

    def test_create_minimal_state(self):
        """Should create state with only required fields"""
        from langgraph_agents import ProjectAnalysisState

        state = ProjectAnalysisState(
            project_id="test_1",
            repo_url="https://github.com/test/repo"
        )

        assert state.project_id == "test_1"
        assert state.repo_url == "https://github.com/test/repo"

    def test_default_values(self):
        """Should have correct default values for optional fields"""
        from langgraph_agents import ProjectAnalysisState

        state = ProjectAnalysisState(
            project_id="test_2",
            repo_url="https://github.com/test/repo"
        )

        assert state.docs == []
        assert state.blueprint == ""
        assert state.questions == []
        assert state.evidence == ""
        assert state.report == ""
        assert state.files_used == set()
        assert state.metadata == {}

    def test_set_blueprint(self):
        """Should allow setting blueprint field"""
        from langgraph_agents import ProjectAnalysisState

        state = ProjectAnalysisState(
            project_id="test_3",
            repo_url="https://github.com/test/repo"
        )
        state.blueprint = "## Technical Profile\n\nPython, Flask"

        assert "Python" in state.blueprint
        assert "Flask" in state.blueprint

    def test_add_questions(self):
        """Should allow adding questions to list"""
        from langgraph_agents import ProjectAnalysisState

        state = ProjectAnalysisState(
            project_id="test_4",
            repo_url="https://github.com/test/repo"
        )
        state.questions = [
            "What testing framework is used?",
            "How is error handling implemented?"
        ]

        assert len(state.questions) == 2

    def test_metadata_storage(self):
        """Should store arbitrary metadata"""
        from langgraph_agents import ProjectAnalysisState

        state = ProjectAnalysisState(
            project_id="test_5",
            repo_url="https://github.com/test/repo"
        )
        state.metadata['processing_time'] = 5.2
        state.metadata['agent_errors'] = []

        assert state.metadata['processing_time'] == 5.2
        assert state.metadata['agent_errors'] == []

    def test_with_documents(self, sample_documents):
        """Should accept documents during initialization"""
        from langgraph_agents import ProjectAnalysisState

        state = ProjectAnalysisState(
            project_id="test_6",
            repo_url="https://github.com/test/repo",
            docs=sample_documents
        )

        assert len(state.docs) == 3


class TestCandidateAssessmentState:
    """Tests for CandidateAssessmentState class."""

    def test_create_minimal_state(self):
        """Should create state with only required fields"""
        from langgraph_agents import CandidateAssessmentState

        state = CandidateAssessmentState(
            candidate_id="cand_001"
        )

        assert state.candidate_id == "cand_001"

    def test_default_values(self):
        """Should have correct default values"""
        from langgraph_agents import CandidateAssessmentState

        state = CandidateAssessmentState(
            candidate_id="cand_002"
        )

        assert state.repo_urls == []
        assert state.projects == []
        assert state.biography == ""
        assert state.encoded_data == {}
        assert state.final_report == ""
        assert state.current_phase == "input"
        assert state.error is None

    def test_add_repo_urls(self):
        """Should accept multiple repo URLs"""
        from langgraph_agents import CandidateAssessmentState

        state = CandidateAssessmentState(
            candidate_id="cand_003",
            repo_urls=[
                "https://github.com/user/repo1",
                "https://github.com/user/repo2",
                "https://github.com/user/repo3"
            ]
        )

        assert len(state.repo_urls) == 3

    def test_set_error(self):
        """Should allow setting error field"""
        from langgraph_agents import CandidateAssessmentState

        state = CandidateAssessmentState(
            candidate_id="cand_004"
        )
        state.error = "API connection failed"

        assert state.error == "API connection failed"

    def test_phase_transitions(self):
        """Should allow changing current phase"""
        from langgraph_agents import CandidateAssessmentState

        state = CandidateAssessmentState(
            candidate_id="cand_005"
        )

        assert state.current_phase == "input"

        state.current_phase = "analysis"
        assert state.current_phase == "analysis"

        state.current_phase = "complete"
        assert state.current_phase == "complete"

    def test_add_project_states(self, sample_project_state):
        """Should accept project states"""
        from langgraph_agents import CandidateAssessmentState

        state = CandidateAssessmentState(
            candidate_id="cand_006"
        )
        state.projects.append(sample_project_state)

        assert len(state.projects) == 1
        assert state.projects[0].project_id == "test_project_1"

    def test_encoded_data_structure(self):
        """Should store encoded JSON data"""
        from langgraph_agents import CandidateAssessmentState

        state = CandidateAssessmentState(
            candidate_id="cand_007"
        )
        state.encoded_data = {
            "skills": ["Python", "JavaScript"],
            "experience_level": "intermediate",
            "vetted_score": 78,
            "projects_analyzed": 3
        }

        assert state.encoded_data["vetted_score"] == 78
        assert "Python" in state.encoded_data["skills"]


class TestStateIntegration:
    """Integration tests for state classes working together."""

    def test_candidate_with_multiple_projects(self):
        """Should handle candidate with multiple project states"""
        from langgraph_agents import CandidateAssessmentState, ProjectAnalysisState

        candidate = CandidateAssessmentState(
            candidate_id="integration_test_001",
            repo_urls=[
                "https://github.com/user/project1",
                "https://github.com/user/project2"
            ]
        )

        # Create project states
        project1 = ProjectAnalysisState(
            project_id="proj_1",
            repo_url="https://github.com/user/project1",
            blueprint="Flask web app",
            questions=["Q1", "Q2"]
        )

        project2 = ProjectAnalysisState(
            project_id="proj_2",
            repo_url="https://github.com/user/project2",
            blueprint="React frontend",
            questions=["Q3", "Q4"]
        )

        candidate.projects = [project1, project2]
        candidate.current_phase = "complete"

        assert len(candidate.projects) == 2
        assert candidate.projects[0].blueprint == "Flask web app"
        assert candidate.projects[1].blueprint == "React frontend"

    def test_state_serialization(self):
        """States should be serializable to dict"""
        from langgraph_agents import ProjectAnalysisState

        state = ProjectAnalysisState(
            project_id="serialize_test",
            repo_url="https://github.com/test/repo",
            blueprint="Test blueprint",
            questions=["Q1", "Q2", "Q3"]
        )

        # Convert to dict
        state_dict = state.model_dump()

        assert state_dict["project_id"] == "serialize_test"
        assert state_dict["blueprint"] == "Test blueprint"
        assert len(state_dict["questions"]) == 3


# ============================================================================
# RUN TESTS
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
