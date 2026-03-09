"""
Final Verification: Custom SQL Agent + Vector Search Pipeline
"""

import os
import logging
import asyncio
from dotenv import load_dotenv

from matching.custom_sql_agent import CustomSQLAgent
from matching.vector_search import VectorSearch

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')

def test_full_pipeline():
    print("\n" + "="*80)
    print("TESTING FULL PIPELINE: Agent -> DB -> Vector Search")
    print("="*80)
    
    # Configure Embedder to use Google (as requested by user)
    os.environ["DEEPWIKI_EMBEDDER_TYPE"] = "ollama"
    
    # 1. Initialize Components
    try:
        agent = CustomSQLAgent()
        
        # Hack for testing: ensure OpenAI key exists for Embedder if using OpenRouter
        # We do this AFTER agent init so agent detects OpenRouter correctly
        if not os.getenv("OPENAI_API_KEY") and os.getenv("OPENROUTER_API_KEY"):
            os.environ["OPENAI_API_KEY"] = os.getenv("OPENROUTER_API_KEY")
            
        vector = VectorSearch()
        print("✅ Components initialized")
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        return

    # 2. Define Project
    project_description = """
    I need a Senior Python Engineer to build a recommendation engine.
    Must have experience with Machine Learning libraries like scikit-learn or LightGBM.
    Knowledge of SQL and Data Engineering (DuckDB, Parquet) is a huge plus.
    Ideally someone who has worked in Travel or E-commerce domains.
    """
    
    print(f"\n📋 Project Description:\n{project_description.strip()}")
    
    # 3. Running SQL Agent
    print(f"\n{'='*40}")
    print("STAGE 1: Custom SQL Agent (Finding Candidates)")
    print(f"{'='*40}")
    
    # The agent loop might talk to DB
    agent_result = agent.find_best_candidates(project_description)
    sql_candidates = agent_result.candidates
    extracted = agent_result.extracted_criteria
    v_query = agent_result.vector_query
    
    print(f"✅ Agent selected {len(sql_candidates)} candidates")
    if extracted:
        print(f"📋 Extracted Criteria: {extracted}")
    if v_query:
        print(f"🔍 Refined Vector Query: '{v_query}'")

    if not sql_candidates:
        print("❌ Agent found 0 candidates. Stopping.")
        return
        
    print(f"\n✅ Candidates found:")
    candidate_ids = []
    for c in sql_candidates:
        print(f"   - {c.candidate_id} (Score: {c.vetted_score}, Tech: {c.tech_stack})")
        candidate_ids.append(c.candidate_id)
        
    # 4. Running Vector Search
    print(f"\n{'='*40}")
    print("STAGE 2: Vector Search (Semantic Ranking)")
    print(f"{'='*40}")
    print(f"🔍 Searching vector matches for {len(candidate_ids)} candidates...")
    
    try:
        query_to_use = v_query or project_description
        vector_matches = vector.search_similar_projects(
            project_description=query_to_use,
            candidate_ids=candidate_ids, # <--- Filtering Qdrant by SQL results
            top_k=5
        )
        
        # 5. Combine Results
        print(f"\n✅ Vector Search returned {len(vector_matches)} ranked matches:")
        
        enhanced = vector.combine_with_sql_results(vector_matches, sql_candidates)
        
        for i, match in enumerate(enhanced, 1):
            print(f"\n{i}. {match.candidate_id}")
            print(f"   Total Score: {match.vector_score:.1f}/100")
            print(f"   Best Match:  {match.best_match_type}")
            print(f"   Reason:      {match.best_match_text[:100]}...")
            print(f"   Tech Stack:  {match.tech_stack}")
            
    except Exception as e:
        print(f"❌ Vector Search failed: {e}")

if __name__ == "__main__":
    test_full_pipeline()
