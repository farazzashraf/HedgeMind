"""
Test script for the Custom SQL Loop Agent
"""

import os
import logging
from dotenv import load_dotenv
from matching.custom_sql_agent import CustomSQLAgent

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(name)s - %(message)s')

def test_custom_agent():
    print("\n" + "="*80)
    print("TESTING CUSTOM SQL AGENT (Iterative Loop)")
    print("="*80)
    
    try:
        agent = CustomSQLAgent()
        
        # Test Case 1: Broad search requiring refinement
        # "Find Python developers" -> might yield too many -> Agent should refine
        query1 = """
        I need a Python developer.
        """
        
        # Test Case 2: Specific search
        query2 = """
        Looking for an expert in Machine Learning with Tensorflow experience.
        Ideally worked in Healthcare domain.
        """
        
        queries = [query1, query2]
        
        for i, q in enumerate(queries, 1):
            print(f"\n{'-'*40}")
            print(f"TEST CASE {i}:")
            print(q.strip())
            print(f"{'-'*40}")
            
            candidates = agent.find_best_candidates(q)
            
            print(f"\n✅ Result: Found {len(candidates)} candidates")
            for c in candidates[:3]:
                print(f"   - {c.get('candidate_id')} (Score: {c.get('vetted_score')})")
                print(f"     Tech: {c.get('tech_stack')}")
                
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_custom_agent()
