import os
import json
import logging
import asyncio
from typing import List
from matching import CustomSQLAgent, VectorSearch, SynthesisAgent, ReasoningAgent
from matching.models import CandidateMatch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_full_autonomous_pipeline():
    print("\n🚀 TESTING 4-STAGE AUTONOMOUS PIPELINE")
    print("="*50)
    
    project_desc = "Looking for a Python developer with experience in machine learning, PyTorch, and SQL databases."
    
    # Stage 1: SQL Agent
    print("\n[Stage 1] SQL Agent exploring database...")
    sql_agent = CustomSQLAgent()
    agent_result = sql_agent.find_best_candidates(project_desc)
    print(f"✅ Found {len(agent_result.candidates)} candidates via autonomous SQL loop.")
    
    if not agent_result.candidates:
        print("❌ No candidates found. Test aborted.")
        return

    # Stage 2: Vector Search
    print("\n[Stage 2] Vector Search ranking candidates...")
    vector_search = VectorSearch()
    candidate_ids = [c.candidate_id for c in agent_result.candidates]
    vector_query = agent_result.vector_query or project_desc
    
    vector_matches = vector_search.search_similar_projects(
        project_description=vector_query,
        candidate_ids=candidate_ids,
        top_k=5
    )
    candidates = vector_search.combine_with_sql_results(vector_matches, agent_result.candidates)
    print(f"✅ Semantic ranking complete. Top candidate: {candidates[0].candidate_id}")

    # Stage 3: Synthesis
    print("\n[Stage 3] Synthesis Agent generating briefs...")
    synthesis_agent = SynthesisAgent()
    candidates = synthesis_agent.synthesize_batch(candidates, project_desc)
    
    for c in candidates[:2]:
        if c.brief:
            print(f"✅ Brief for {c.candidate_id}: {c.brief.selection_rationale[:100]}...")
        if c.vector_highlights:
            print(f"🔍 Vector Highlights collected: {list(c.vector_highlights.keys())}")

    # Stage 4: Reasoning
    print("\n[Stage 4] Reasoning Agent performing debate...")
    reasoning_agent = ReasoningAgent()
    
    final_matches = []
    for c in candidates[:3]: # Limit for test speed
        evaluated = reasoning_agent.evaluate_candidate(c, project_desc)
        final_matches.append(evaluated)
        print(f"✅ Debate complete for {c.candidate_id}. Final Score: {evaluated.combined_score}")

    print("\n" + "="*50)
    print("🏆 FINAL RANKING & REASONING")
    for i, m in enumerate(final_matches, 1):
        print(f"{i}. {m.candidate_id} | Score: {int(m.combined_score)} | Rationale: {m.brief.selection_rationale if m.brief else 'N/A'}")
    
if __name__ == "__main__":
    asyncio.run(test_full_autonomous_pipeline())
