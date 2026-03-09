# """
# Vector Search - Semantic similarity search across Qdrant collections

# USAGE IN NEW PIPELINE (Stage 1):
# - Use search_similar_projects() for basic semantic search
# - Results are combined with SQL via RRF in hybrid_search.py
# - LLM-driven investigation happens in agentic_ranker.py (Stage 2)

# LEGACY MODES (not used in new pipeline):
# - search_controlled() - Per-candidate LLM-driven search
# - search_and_explain() - LLM explanation generation
# These are kept for backward compatibility but not used in the new 3-stage pipeline.
# """

# import logging
# import asyncio
# import json
# from typing import List, Dict, Any, Optional
# from dataclasses import dataclass, field
# from openai import AsyncOpenAI
# import re
# import os

# from matching.models import CandidateMatch

# logger = logging.getLogger(__name__)


# @dataclass
# class VectorMatch:
#     """Represents a candidate with vector similarity scores"""
#     candidate_id: str
    
#     # Individual collection scores
#     blueprint_score: float = 0.0
#     evidence_score: float = 0.0
#     report_score: float = 0.0
#     repo_score: float = 0.0
#     biography_score: float = 0.0
#     skills_score: float = 0.0  # <--- NEW
    
#     # Aggregated vector score (weighted)
#     vector_score: float = 0.0
    
#     # Highlights from each collection
#     highlights: Dict[str, str] = field(default_factory=dict)
    
#     # Best matching project details (legacy/convenience)
#     best_project_id: Optional[str] = None
#     best_match_type: Optional[str] = None
#     best_match_text: Optional[str] = None
    
#     # Metadata from SQL filter (if available)
#     sql_score: float = 0.0
#     vetted_score: int = 0
#     tech_stack: List[str] = field(default_factory=list)
#     domains: List[str] = field(default_factory=list)


# class VectorSearch:
#     """
#     Multi-collection semantic search using Qdrant
    
#     Searches across:
#     - project_blueprints (35% weight) - Architecture similarity
#     - project_evidence (30% weight) - Code patterns similarity  
#     - project_reports (15% weight) - Assessment similarity
#     - biography (10% weight) - Professional narrative & soft skills
#     - repo_documents (10% weight) - Implementation details
    
#     Usage:
#         vector_search = VectorSearch()
#         matches = vector_search.search_similar_projects(
#             project_description="Build a REST API with FastAPI",
#             candidate_ids=["cand_1", "cand_2", "cand_3"]
#         )
#     """
    
#     # Collection weights (must sum to 1.0)
#     WEIGHTS = {
#         'blueprints': 0.30,      # Architecture
#         'evidence': 0.30,        # Code patterns
#         'skills': 0.15,          # Tech profile
#         'reports': 0.15,         # Assessment summary
#         'biography': 0.10,       # Professional narrative
#     }
    
#     def __init__(self):
#         """Initialize Vector Search with Qdrant client and embedder"""
#         try:
#             # Import existing infrastructure
#             from database.qdrant_client import QdrantVectorDB
#             from api.tools.embedder import get_embedder
            
#             self.qdrant = QdrantVectorDB()
            
#             # Smart embedder detection
#             from api.config import get_embedder_type
#             e_type = get_embedder_type()
            
#             # 2. Implement Fallback Chain if the preferred type is 'openai'
#             if e_type == 'openai':
#                 if os.getenv("OPENAI_API_KEY"):
#                     # ✅ Plan A: OpenAI Key exists, stick with OpenAI
#                     pass 
#                 elif os.getenv("GOOGLE_API_KEY"):
#                     # ⚠️ Plan B: OpenAI missing, but Google exists
#                     logger.warning("⚠️ OPENAI_API_KEY not found. Falling back to 'google' embeddings.")
#                     e_type = 'google'
#                 else:
#                     # ⚠️ Plan C: Both keys missing, force Local Ollama
#                     logger.warning("⚠️ No Cloud API Keys found. Falling back to local 'ollama' embeddings.")
#                     e_type = 'ollama'
            
#             self.embedder = get_embedder(embedder_type=e_type)
            
#             logger.info("Vector Search initialized with Qdrant and embedder")
            
#         except Exception as e:
#             logger.error(f"Failed to initialize Vector Search: {e}")
#             raise
    
#     def search_similar_projects(
#         self,
#         project_description: str,
#         candidate_ids: Optional[List[str]] = None,
#         top_k: int = 15,
#         min_similarity: float = 0.05
#     ) -> List[VectorMatch]:
#         """
#         Search for candidates with similar past projects
        
#         Args:
#             project_description: Client's project description
#             candidate_ids: Filter to only these candidates (from SQL filter)
#             top_k: Number of top matches to return
#             min_similarity: Minimum similarity threshold (0.0-1.0)
        
#         Returns:
#             List of VectorMatch objects ranked by similarity
#         """
#         logger.info(f"Searching for similar projects to: '{project_description}...'")
        
#         # Embed the project description
#         try:
#             output = self.embedder(project_description)
            
#             # Handle AdalFlow EmbedderOutput
#             if hasattr(output, 'data') and output.data:
#                 # Extract first embedding from response
#                 query_embedding = output.data[0].embedding
#             elif hasattr(output, 'embedding'): 
#                  # Some clients might return object with embedding attr
#                  query_embedding = output.embedding
#             elif isinstance(output, list):
#                  # Raw list
#                  query_embedding = output
#             else:
#                  logger.error(f"Unknown embedder output format: {type(output)}")
#                  return []
                 
#             logger.debug(f"Generated embedding with dimension: {len(query_embedding)}")
#         except Exception as e:
#             logger.error(f"Failed to embed project description: {e}")
#             return []
        
#         # Search each collection
#         # We increase the limit per collection to ensure we have enough candidates overlap
#         search_limit = top_k * 3
        
#         blueprint_results = self._search_blueprints(query_embedding, candidate_ids, search_limit)
#         evidence_results = self._search_evidence(query_embedding, candidate_ids, search_limit)
#         report_results = self._search_reports(query_embedding, candidate_ids, search_limit)
#         biography_results = self._search_biography(query_embedding, candidate_ids, search_limit)
#         skills_results = self._search_skills(query_embedding, candidate_ids, search_limit)
        
#         logger.info(f"Unified Search results: {len(blueprint_results)} bps, {len(evidence_results)} ev, "
#                    f"{len(report_results)} rpts, {len(biography_results)} bios, {len(skills_results)} skills")
        
#         # Aggregate scores per candidate
#         candidate_scores = self._aggregate_scores(
#             blueprint_results,
#             evidence_results,
#             report_results,
#             biography_results,
#             skills_results
#         )
        
#         # Filter by minimum similarity
#         filtered = [
#             match for match in candidate_scores.values()
#             if match.vector_score >= min_similarity
#         ]
        
#         # Sort by vector score
#         filtered.sort(key=lambda x: x.vector_score, reverse=True)
        
#         # Return top K
#         top_matches = filtered[:top_k]
        
#         logger.info(f"Vector Search found {len(top_matches)} candidates above {min_similarity} threshold")
        
#         if top_matches:
#             logger.info(f"Top match: {top_matches[0].candidate_id} (score: {top_matches[0].vector_score:.2f})")
        
#         return top_matches

#     async def search_controlled(
#         self,
#         project_description: str,
#         candidate_ids: Optional[List[str]] = None,
#         top_k: int = 15,
#         max_iters: int = 3,
#         min_confidence: float = 0.75
#     ) -> List["VectorMatch"]:
#         """
#         LLM-driven retrieval controller.

#         The LLM returns retrieval actions (search commands) which this method
#         executes against vector collections. The loop continues until the LLM
#         returns a final justification with sufficient confidence or max_iters
#         is reached.

#         Output: enriched VectorMatch list with LLM justification and collected snippets.
#         """
#         # Start with initial candidates from vector search
#         top_matches = self.search_similar_projects(project_description, candidate_ids, top_k)

#         # LLM client (local Ollama)
#         llm = AsyncOpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
#         model = "deepseek-coder-v2"

#         COLLECTION_WHITELIST = {'blueprints', 'evidence', 'reports', 'biography', 'repo_documents'}

#         async def execute_search_action(action: Dict[str, Any]) -> List[Dict[str, Any]]:
#             coll = action.get('collection')
#             query = action.get('query')
#             limit = int(action.get('top_k', 5))
#             cid = action.get('candidate_id')

#             # sanitize
#             if coll not in COLLECTION_WHITELIST:
#                 return []
#             limit = max(1, min(20, limit))
#             try:
#                 out = self.embedder(query)
#                 if hasattr(out, 'data') and out.data:
#                     q_emb = out.data[0].embedding
#                 elif hasattr(out, 'embedding'):
#                     q_emb = out.embedding
#                 elif isinstance(out, list):
#                     q_emb = out
#                 else:
#                     q_emb = None
#             except Exception:
#                 q_emb = None

#             if q_emb is None:
#                 return []

#             # dispatch to collection searchers
#             try:
#                 if coll == 'blueprints':
#                     results = self._search_blueprints(q_emb, [cid] if cid else None, limit)
#                 elif coll == 'evidence':
#                     results = self._search_evidence(q_emb, [cid] if cid else None, limit)
#                 elif coll == 'reports':
#                     results = self._search_reports(q_emb, [cid] if cid else None, limit)
#                 elif coll == 'biography':
#                     results = self._search_biography(q_emb, [cid] if cid else None, limit)
#                 else:
#                     results = []
#             except Exception:
#                 results = []

#             # Normalize results to minimal evidence form
#             evidence = []
#             for r in results:
#                 evidence.append({
#                     'collection': coll,
#                     'candidate_id': r.get('candidate_id'),
#                     'score': float(r.get('score', 0)),
#                     'text': (r.get('text') or r.get('snippet') or '')[:800],
#                     'project_id': r.get('project_id')
#                 })
#             return evidence

#         def extract_json(s: str) -> Optional[Any]:
#             # Try strict parse first
#             try:
#                 return json.loads(s)
#             except Exception:
#                 # Fallback: extract first JSON object/array substring
#                 m1 = re.search(r'\[\s*\{', s)
#                 m2 = re.search(r'\{', s)
#                 start = None
#                 if m1:
#                     start = m1.start()
#                 elif m2:
#                     start = m2.start()
#                 end = s.rfind('}')
#                 if start is not None and end != -1 and end > start:
#                     try:
#                         return json.loads(s[start:end+1])
#                     except Exception:
#                         return None
#             return None

#         # Controller loop per candidate
#         for match in top_matches:
#             try:
#                 collected_snippets: List[str] = []
#                 llm_confidence = 0.0
#                 llm_justification = ''

#                 # Initial prompt: ask for actions
#                 system_instructions = (
#                     "You are a retrieval planner. You will propose a sequence of retrieval actions to find evidence "
#                     "about a single candidate's suitability for a project. Respond ONLY with JSON. Allowed actions:\n"
#                     "1) {\"action\": \"search\", \"collection\": <one of blueprints,evidence,reports,biography,skills>, "
#                     "\"query\": <search phrase>, \"top_k\": <int 1-20>, \"candidate_id\": <candidate id>}\n"
#                     "2) {\"action\": \"final\", \"justification\": <string>, \"confidence\": <0-100>}\n"
#                     "Start by proposing 1-3 search actions that are most likely to produce evidence. Do not include any other fields."
#                 )

#                 # Seed round: give brief context and existing highlights
#                 seed_evidence = ''
#                 if match.highlights:
#                     for k, v in match.highlights.items():
#                         seed_evidence += f"- {k}: {v[:300]}\n"

#                 user_prompt = (
#                     f"PROJECT: {project_description}\nCANDIDATE_ID: {match.candidate_id}\n"
#                     f"EXISTING_EVIDENCE:\n{seed_evidence}\n\n"
#                     "Please produce a JSON array of actions (search or final)."
#                 )

#                 for iteration in range(max_iters):
#                     # Call planner
#                     try:
#                         planner_resp = await llm.chat.completions.create(
#                             model=model,
#                             messages=[{"role": "system", "content": system_instructions},
#                                       {"role": "user", "content": user_prompt}],
#                             response_format={"type": "json_text"}
#                         )
#                         raw = planner_resp.choices[0].message.content
#                     except Exception as e:
#                         logger.debug(f"Planner call failed for {match.candidate_id}: {e}")
#                         break

#                     parsed = extract_json(raw if isinstance(raw, str) else str(raw))
#                     if not parsed:
#                         logger.debug(f"Planner returned unparsable JSON for {match.candidate_id}: {raw}")
#                         break

#                     actions = parsed if isinstance(parsed, list) else [parsed]

#                     # Execute actions and accumulate evidence
#                     round_evidence: List[Dict[str, Any]] = []
#                     final_action = None
#                     for act in actions:
#                         a_type = act.get('action')
#                         if a_type == 'search':
#                             # validate
#                             coll = act.get('collection')
#                             if coll not in COLLECTION_WHITELIST:
#                                 continue
#                             act['candidate_id'] = act.get('candidate_id') or match.candidate_id
#                             ev = await execute_search_action(act)
#                             round_evidence.extend(ev)
#                         elif a_type == 'final':
#                             final_action = act
#                         else:
#                             # unknown action - ignore
#                             continue

#                     # Merge evidence into collected_snippets
#                     for e in round_evidence:
#                         txt = e.get('text')
#                         if txt and txt not in collected_snippets:
#                             collected_snippets.append(txt)

#                     # If final action present, use it
#                     if final_action:
#                         llm_justification = final_action.get('justification') or llm_justification
#                         conf_val = final_action.get('confidence', 0)
#                         try:
#                             llm_confidence = float(conf_val) / 100.0 if conf_val > 1.5 else float(conf_val)
#                         except Exception:
#                             llm_confidence = 0.0
#                         # attach and stop if confident
#                         match.highlights = match.highlights or {}
#                         match.highlights['llm_justification'] = (llm_justification or '')[:800]
#                         match.highlights['llm_confidence'] = round(llm_confidence * 100, 2)
#                         if llm_confidence >= min_confidence:
#                             break
#                         # else continue: give LLM the new evidence and ask for next actions
#                         # prepare next user_prompt
#                         evidence_summary = '\n'.join([f"- [{e['collection']}] {e['text'][:300]}" for e in round_evidence[:6]])
#                         user_prompt = (
#                             f"PROJECT: {project_description}\nCANDIDATE_ID: {match.candidate_id}\n"
#                             f"NEW_EVIDENCE:\n{evidence_summary}\n\n"
#                             "You may return more search actions or a final action. Respond with JSON only."
#                         )

#                     else:
#                         # No final action; prepare next prompt with evidence and loop
#                         if round_evidence:
#                             evidence_summary = '\n'.join([f"- [{e['collection']}] {e['text'][:300]}" for e in round_evidence[:6]])
#                             user_prompt = (
#                                 f"PROJECT: {project_description}\nCANDIDATE_ID: {match.candidate_id}\n"
#                                 f"NEW_EVIDENCE:\n{evidence_summary}\n\n"
#                                 "Please propose next actions or return a final action. Respond JSON only."
#                             )
#                         else:
#                             # No new evidence produced; stop to avoid infinite loop
#                             break

#                 # final attachments
#                 match.best_match_text = match.highlights.get('llm_justification') or match.best_match_text
#                 if collected_snippets:
#                     match.highlights['explain_snippets'] = '\n'.join(collected_snippets[:12])

#             except Exception as e:
#                 logger.debug(f"search_controlled failed for {match.candidate_id}: {e}")

#         return top_matches
    
#     def _search_blueprints(
#         self,
#         query_embedding: List[float],
#         candidate_ids: Optional[List[str]],
#         limit: int
#     ) -> List[Dict[str, Any]]:
#         """Search blueprints in unified collection"""
#         try:
#             results = self.qdrant.search_unified(
#                 query_embedding=query_embedding,
#                 limit=limit,
#                 score_threshold=0.05,
#                 content_types=["blueprint"]
#             )
#             if candidate_ids:
#                 results = [r for r in results if r.get('candidate_id') in candidate_ids]
#             return results
#         except Exception as e:
#             logger.error(f"Error searching blueprints in unified: {e}")
#             return []
    
#     def _search_evidence(
#         self,
#         query_embedding: List[float],
#         candidate_ids: Optional[List[str]],
#         limit: int
#     ) -> List[Dict[str, Any]]:
#         """Search evidence patterns in unified collection"""
#         try:
#             results = self.qdrant.search_unified(
#                 query_embedding=query_embedding,
#                 limit=limit,
#                 score_threshold=0.05,
#                 content_types=["evidence"]
#             )
#             if candidate_ids:
#                 results = [r for r in results if r.get('candidate_id') in candidate_ids]
#             return results
#         except Exception as e:
#             logger.error(f"Error searching evidence in unified: {e}")
#             return []
    
#     def _search_reports(
#         self,
#         query_embedding: List[float],
#         candidate_ids: Optional[List[str]],
#         limit: int
#     ) -> List[Dict[str, Any]]:
#         """Search project reports in unified collection"""
#         try:
#             results = self.qdrant.search_unified(
#                 query_embedding=query_embedding,
#                 limit=limit,
#                 score_threshold=0.05,
#                 content_types=["report"]
#             )
#             if candidate_ids:
#                 results = [r for r in results if r.get('candidate_id') in candidate_ids]
#             return results
#         except Exception as e:
#             logger.error(f"Error searching reports in unified: {e}")
#             return []

#     def _search_biography(
#         self,
#         query_embedding: List[float],
#         candidate_ids: Optional[List[str]],
#         limit: int
#     ) -> List[Dict[str, Any]]:
#         """Search candidate biography in unified collection"""
#         try:
#             results = self.qdrant.search_unified(
#                 query_embedding=query_embedding,
#                 limit=limit,
#                 score_threshold=0.05,
#                 content_types=["biography"]
#             )
#             if candidate_ids:
#                 results = [r for r in results if r.get('candidate_id') in candidate_ids]
#             return results
#         except Exception as e:
#             logger.error(f"Error searching biographies in unified: {e}")
#             return []

#     def _search_skills(
#         self,
#         query_embedding: List[float],
#         candidate_ids: Optional[List[str]],
#         limit: int
#     ) -> List[Dict[str, Any]]:
#         """Search candidate skills/profile in unified collection (NEW)"""
#         try:
#             results = self.qdrant.search_unified(
#                 query_embedding=query_embedding,
#                 limit=limit,
#                 score_threshold=0.05,
#                 content_types=["skills"]
#             )
#             if candidate_ids:
#                 results = [r for r in results if r.get('candidate_id') in candidate_ids]
#             return results
#         except Exception as e:
#             logger.error(f"Error searching skills in unified: {e}")
#             return []
    
#     # Removed _search_repo_documents as it's excluded from Unified Search
    
#     def _aggregate_scores(
#         self,
#         blueprint_results: List[Dict],
#         evidence_results: List[Dict],
#         report_results: List[Dict],
#         biography_results: List[Dict],
#         skills_results: List[Dict]
#     ) -> Dict[str, VectorMatch]:
#         """
#         Aggregate scores from all collections with weights
#         """
#         candidate_matches: Dict[str, VectorMatch] = {}
        
#         # Helper to get or create match
#         def get_match(c_id):
#             if c_id not in candidate_matches:
#                 candidate_matches[c_id] = VectorMatch(candidate_id=c_id)
#             return candidate_matches[c_id]

#         # Process blueprints (35% weight)
#         for result in blueprint_results:
#             cand_id = result['candidate_id']
#             score = result['score']
#             text = result.get('text', '')[:300]
            
#             match = get_match(cand_id)
#             if score > match.blueprint_score:
#                 match.blueprint_score = score
#                 match.best_project_id = result.get('project_id')
#                 match.best_match_type = 'blueprint'
#                 match.best_match_text = text
#                 match.highlights['blueprints'] = text
        
#         # Process evidence (30% weight)
#         for result in evidence_results:
#             cand_id = result['candidate_id']
#             score = result['score']
#             text = result.get('text', '')[:300]
            
#             match = get_match(cand_id)
#             if score > match.evidence_score:
#                 match.evidence_score = score
#                 match.highlights['evidence'] = text
        
#         # Process reports (15% weight)
#         for result in report_results:
#             cand_id = result['candidate_id']
#             score = result['score']
#             text = result.get('text', '')[:300]
            
#             match = get_match(cand_id)
#             if score > match.report_score:
#                 match.report_score = score
#                 match.highlights['reports'] = text

#         # Process biography (10% weight)
#         for result in biography_results:
#             cand_id = result['candidate_id']
#             score = result['score']
#             text = result.get('text', '')[:300]
            
#             match = get_match(cand_id)
#             if score > match.biography_score:
#                 match.biography_score = score
#                 match.highlights['biography'] = text

#         # Process skills (15% weight) <--- NEW
#         for result in skills_results:
#             cand_id = result['candidate_id']
#             score = result['score']
#             text = result.get('text', '')[:300]
            
#             match = get_match(cand_id)
#             if score > match.skills_score:
#                 match.skills_score = score
#                 match.highlights['skills'] = text
        
#         # Calculate weighted vector score for each candidate
#         for match in candidate_matches.values():
#             match.vector_score = (
#                 match.blueprint_score * self.WEIGHTS['blueprints'] +
#                 match.evidence_score * self.WEIGHTS['evidence'] +
#                 match.skills_score * self.WEIGHTS['skills'] +
#                 match.report_score * self.WEIGHTS['reports'] +
#                 match.biography_score * self.WEIGHTS['biography']
#             )
            
#             # Normalize to 0-100 scale
#             match.vector_score = round(match.vector_score * 100, 2)
        
#         return candidate_matches

#     async def search_and_explain(
#         self,
#         project_description: str,
#         candidate_ids: Optional[List[str]] = None,
#         top_k: int = 15,
#         max_iter_per_candidate: int = 3,
#         min_confidence: float = 0.75
#     ) -> List["VectorMatch"]:
#         """
#         Extended search that collects per-candidate snippets across collections
#         and generates a short text justification built from the strongest highlights.

#         This is intentionally lightweight (no extra LLM calls) and consolidates
#         the top snippets per collection for each candidate so downstream agents
#         (categorizer / reasoning / synthesis) have richer input.
#         """
#         # Start with regular top matches (synchronous helper)
#         top_matches = self.search_similar_projects(project_description, candidate_ids, top_k)

#         # Prepare LLM client (local Ollama deepseek-coder-v2)
#         llm_client = AsyncOpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
#         model = "deepseek-coder-v2"

#         # Helper to safely append unique snippets
#         def add_unique(target: List[str], s: str, limit: int = 6):
#             if not s:
#                 return
#             if s in target:
#                 return
#             target.append(s)
#             # keep bounded
#             if len(target) > limit:
#                 del target[limit:]

#         # Iterate per candidate and perform iterative LLM-backed explanation
#         for match in top_matches:
#             try:
#                 # Seed snippets with focused collection searches
#                 limit = 6
#                 # Use project_description fallback for initial embedding
#                 try:
#                     emb_seed = self.embedder(match.best_match_text or project_description)
#                     if hasattr(emb_seed, 'data') and emb_seed.data:
#                         q_emb = emb_seed.data[0].embedding
#                     elif hasattr(emb_seed, 'embedding'):
#                         q_emb = emb_seed.embedding
#                     elif isinstance(emb_seed, list):
#                         q_emb = emb_seed
#                     else:
#                         q_emb = None
#                 except Exception:
#                     q_emb = None

#                 snippets: List[str] = []

#                 if q_emb is not None:
#                     blue = self._search_blueprints(q_emb, [match.candidate_id], limit)
#                     ev = self._search_evidence(q_emb, [match.candidate_id], limit)
#                     rep = self._search_reports(q_emb, [match.candidate_id], limit)
#                     bio = self._search_biography(q_emb, [match.candidate_id], limit)
#                     repo = self._search_repo_documents(q_emb, [match.candidate_id], limit)

#                     def get_text(r):
#                         return (r.get('text') or r.get('snippet') or '')[:800]

#                     for r in (blue + ev + rep + bio):
#                         add_unique(snippets, get_text(r), limit)

#                     # Attach initial highlights if absent
#                     if not match.highlights:
#                         match.highlights = {}
#                         if blue:
#                             match.highlights['blueprints'] = get_text(blue[0])
#                         if ev:
#                             match.highlights['evidence'] = get_text(ev[0])
#                         if rep:
#                             match.highlights['reports'] = get_text(rep[0])
#                         if bio:
#                             match.highlights['biography'] = get_text(bio[0])

#                 # Iterative LLM refinement
#                 confidence = 0.0
#                 justification = match.best_match_text or ''

#                 for iteration in range(max_iter_per_candidate):
#                     # Build compact prompt
#                     evidence_block = "\n".join([f"- {s[:400]}" for s in snippets[:6]]) if snippets else "No direct snippets available."
#                     prompt = f"""
# You are an assistant that explains why a given candidate is suitable for a project using available evidence.

# PROJECT: {project_description}
# CANDIDATE_ID: {match.candidate_id}
# EVIDENCE_SNIPPETS:
# {evidence_block}

# Task: Return a JSON object ONLY with these fields:
# 1) "justification": single-line 1-2 sentence explanation why the candidate fits.
# 2) "confidence": integer 0-100 representing confidence in the justification.
# 3) "suggested_search_terms": array of 0..5 short phrases to run additional semantic searches for missing evidence.

# Example:
# {{"justification":"...","confidence":82,"suggested_search_terms":["Postgres migrations","async workers"]}}
# """

#                     try:
#                         resp = await llm_client.chat.completions.create(
#                             model=model,
#                             messages=[{"role": "user", "content": prompt}],
#                             response_format={"type": "json_object"}
#                         )

#                         # Defensive handling - content might be string or dict
#                         raw = resp.choices[0].message.content
#                         if isinstance(raw, str):
#                             try:
#                                 parsed = json.loads(raw)
#                             except Exception:
#                                 # If response is not strict JSON, attempt to extract JSON substring
#                                 m = json.loads(raw[raw.find('{'):raw.rfind('}')+1]) if '{' in raw and '}' in raw else None
#                                 parsed = m if m else {}
#                         elif isinstance(raw, dict):
#                             parsed = raw
#                         else:
#                             parsed = {}

#                         justification = parsed.get('justification') or parsed.get('reason') or justification
#                         confidence = float(parsed.get('confidence') or parsed.get('score') or 0) / 100.0 if parsed.get('confidence') is not None else parsed.get('confidence', 0)
#                         # Normalize if response provided 0-100 or 0-1
#                         try:
#                             if confidence > 1.5:
#                                 confidence = float(parsed.get('confidence')) / 100.0
#                         except Exception:
#                             pass

#                         suggested = parsed.get('suggested_search_terms') or parsed.get('suggested_terms') or []
#                         if isinstance(suggested, str):
#                             suggested = [s.strip() for s in suggested.split(',') if s.strip()]

#                     except Exception as e:
#                         logger.debug(f"LLM explain call failed for {match.candidate_id}: {e}")
#                         suggested = []
#                         justification = justification or (match.best_match_text or 'No justification')
#                         confidence = 0.0

#                     # Attach LLM outputs into highlights
#                     match.highlights = match.highlights or {}
#                     match.highlights['llm_justification'] = (justification or '')[:600]
#                     match.highlights['llm_confidence'] = round(confidence * 100, 2)

#                     # Stop if confidence threshold reached
#                     if confidence >= min_confidence:
#                         break

#                     # Otherwise, expand evidence using suggested terms
#                     new_hits = []
#                     for term in suggested[:4]:
#                         try:
#                             term_emb_out = self.embedder(term)
#                             if hasattr(term_emb_out, 'data') and term_emb_out.data:
#                                 term_emb = term_emb_out.data[0].embedding
#                             elif hasattr(term_emb_out, 'embedding'):
#                                 term_emb = term_emb_out.embedding
#                             elif isinstance(term_emb_out, list):
#                                 term_emb = term_emb_out
#                             else:
#                                 term_emb = None
#                         except Exception:
#                             term_emb = None

#                         if term_emb is None:
#                             continue

#                         b2 = self._search_blueprints(term_emb, [match.candidate_id], 4)
#                         e2 = self._search_evidence(term_emb, [match.candidate_id], 4)
#                         r2 = self._search_reports(term_emb, [match.candidate_id], 4)
#                         bio2 = self._search_biography(term_emb, [match.candidate_id], 4)
#                         repo2 = self._search_repo_documents(term_emb, [match.candidate_id], 4)

#                         for r in (b2 + e2 + r2 + bio2 + repo2):
#                             txt = (r.get('text') or r.get('snippet') or '')[:800]
#                             if txt and txt not in snippets:
#                                 add_unique(snippets, txt, 12)
#                                 new_hits.append(txt)

#                     # If no new hits and confidence still low, break to avoid wasted loops
#                     if not new_hits:
#                         break

#                 # Final attachments
#                 match.best_match_text = (justification or match.best_match_text or '')[:800]
#                 if snippets:
#                     match.highlights['explain_snippets'] = '\n'.join(snippets[:12])

#             except Exception as e:
#                 logger.debug(f"Iterative explain failed for {match.candidate_id}: {e}")

#         return top_matches
    
#     def combine_with_sql_results(
#         self,
#         vector_matches: List[VectorMatch],
#         sql_matches: List[CandidateMatch]
#     ) -> List[VectorMatch]:
#         """Combine vector search results with SQL filter metadata"""
#         # Create lookup dict for SQL results
#         sql_lookup = {match.candidate_id: match for match in sql_matches}
        
#         # Enhance vector matches with SQL data
#         enhanced = []
#         for vmatch in vector_matches:
#             if vmatch.candidate_id in sql_lookup:
#                 sql_match = sql_lookup[vmatch.candidate_id]
                
#                 # Add SQL metadata
#                 vmatch.sql_score = sql_match.sql_score
#                 vmatch.vetted_score = sql_match.vetted_score
#                 vmatch.tech_stack = sql_match.tech_stack
#                 vmatch.domains = sql_match.domains
                
#                 # Add highlighting data back to SQL match if needed
#                 sql_match.vector_highlights = vmatch.highlights
#                 sql_match.best_match_text = vmatch.best_match_text
#                 sql_match.best_match_type = vmatch.best_match_type
                
#                 enhanced.append(vmatch)
        
#         return enhanced


# # Convenience function
# def search_similar_projects(
#     project_description: str,
#     candidate_ids: Optional[List[str]] = None,
#     top_k: int = 15
# ) -> List[VectorMatch]:
#     """Quick vector search function"""
#     vs = VectorSearch()
#     return vs.search_similar_projects(project_description, candidate_ids, top_k)


# async def search(
#     project_description: str,
#     candidate_ids: Optional[List[str]] = None,
#     top_k: int = 15,
#     mode: str = 'controlled',
#     **kwargs
# ) -> List[VectorMatch]:
#     """
#     Unified async search API.

#     Modes:
#     - 'fast' -> synchronous similarity search (runs in thread)
#     - 'explain' -> `search_and_explain` (async)
#     - 'controlled' -> `search_controlled` (async, LLM-driven controller)

#     Additional mode-specific kwargs are forwarded to the underlying methods
#     (e.g., `max_iters`, `min_confidence`, `max_iter_per_candidate`).
#     """
#     vs = VectorSearch()
#     m = (mode or 'controlled').lower()

#     if m == 'fast':
#         return await asyncio.to_thread(vs.search_similar_projects, project_description, candidate_ids, top_k)
#     elif m == 'explain':
#         return await vs.search_and_explain(project_description, candidate_ids, top_k, **kwargs)
#     elif m == 'controlled':
#         return await vs.search_controlled(project_description, candidate_ids, top_k, **kwargs)
#     else:
#         raise ValueError(f"Unknown search mode: {mode}. Supported: fast, explain, controlled")


# if __name__ == "__main__":
#     # Test vector search
#     import sys
    
#     logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
#     print("\n" + "="*80)
#     print("VECTOR SEARCH TEST")
#     print("="*80)
    
#     try:
#         vs = VectorSearch()
        
#         # Test queries
#         test_queries = [
#             "Build a machine learning model for customer churn prediction",
#             "Create a REST API with FastAPI and PostgreSQL",
#             "Frontend dashboard with React and charts"
#         ]
        
#         for i, query in enumerate(test_queries, 1):
#             print(f"\n{'='*80}")
#             print(f"TEST {i}: {query}")
#             print(f"{'='*80}")
            
#             matches = vs.search_similar_projects(
#                 project_description=query,
#                 candidate_ids=None,  # Search all candidates
#                 top_k=5
#             )
            
#             print(f"\nFound {len(matches)} matches")
            
#             if matches:
#                 print("\nTop 3 Matches:")
#                 for j, match in enumerate(matches[:3], 1):
#                     print(f"\n{j}. {match.candidate_id}")
#                     print(f"   Vector Score:    {match.vector_score:.1f}/100")
#                     print(f"   Blueprint Score: {match.blueprint_score:.3f}")
#                     print(f"   Evidence Score:  {match.evidence_score:.3f}")
#                     print(f"   Report Score:    {match.report_score:.3f}")
#                     print(f"   Bio Score:       {match.biography_score:.3f}")
#                     print(f"   Best Match Type: {match.best_match_type or 'N/A'}")
        
#         print("\n" + "="*80)
#         print("✅ VECTOR SEARCH TEST COMPLETE")
#         print("="*80 + "\n")
        
#     except Exception as e:
#         print(f"\n❌ TEST FAILED: {e}")

"""
Vector Search - Stage 1B of Matching Pipeline
Semantic similarity search across Qdrant unified collection
"""

import logging
import asyncio
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from openai import AsyncOpenAI
import os

logger = logging.getLogger(__name__)


@dataclass
class VectorMatch:
    """Represents a candidate with vector similarity scores"""
    candidate_id: str
    
    # Individual content type scores
    blueprint_score: float = 0.0
    evidence_score: float = 0.0
    report_score: float = 0.0
    biography_score: float = 0.0
    skills_score: float = 0.0
    repo_score: float = 0.0
    
    # Aggregated vector score (weighted)
    vector_score: float = 0.0
    
    # Highlights from each content type
    highlights: Dict[str, str] = field(default_factory=dict)
    
    # Best matching snippet
    best_match_type: Optional[str] = None
    best_match_text: Optional[str] = None


class VectorSearch:
    """
    Unified semantic search using 2 Qdrant collections:
    1. Unified Collection (biography, evidence, blueprints, reports, skills)
    2. Repo Documents Collection (code files)
    
    Weights:
    - Blueprints: 30% - Architecture similarity
    - Evidence: 30% - Code patterns similarity  
    - Skills: 15% - Tech profile
    - Reports: 15% - Assessment summary
    - Biography: 10% - Professional narrative
    """
    
    WEIGHTS = {
        'blueprints': 0.30,
        'evidence': 0.30,
        'skills': 0.15,
        'reports': 0.15,
        'biography': 0.10,
    }
    
    def __init__(self):
        """Initialize with Qdrant client and embedder"""
        try:
            from database.qdrant_client import QdrantVectorDB
            from api.tools.embedder import get_embedder
            from api.config import get_embedder_type
            
            self.qdrant = QdrantVectorDB()
            
            # Smart embedder detection with fallback
            e_type = get_embedder_type()
            if e_type == 'openai':
                if os.getenv("OPENAI_API_KEY"):
                    pass 
                # elif os.getenv("GOOGLE_API_KEY"):
                #     logger.warning("⚠️ OPENAI_API_KEY not found. Falling back to 'google' embeddings.")
                #     e_type = 'google'
                else:
                    logger.warning("⚠️ No Cloud API Keys found. Falling back to local 'ollama' embeddings.")
                    e_type = 'ollama'
            
            self.embedder = get_embedder(embedder_type=e_type)
            logger.info("✅ Vector Search initialized")
            
        except Exception as e:
            logger.error(f"Vector Search init failed: {e}")
            raise
    
    def search_similar_projects(
        self,
        project_description: str,
        candidate_ids: Optional[List[str]] = None,
        top_k: int = 15,
        min_similarity: float = 0.05
    ) -> List[VectorMatch]:
        """
        Search for candidates with similar past projects
        
        Args:
            project_description: Client's project description
            candidate_ids: Filter to only these candidates (from SQL)
            top_k: Number of results
            min_similarity: Minimum similarity threshold
        
        Returns:
            List of VectorMatch ranked by similarity
        """
        logger.info(f"🔍 Vector search: '{project_description[:80]}...'")
        
        # Embed query
        try:
            output = self.embedder(project_description)
            
            if hasattr(output, 'data') and output.data:
                query_embedding = output.data[0].embedding
            elif hasattr(output, 'embedding'): 
                query_embedding = output.embedding
            elif isinstance(output, list):
                query_embedding = output
            else:
                logger.error(f"Unknown embedder output: {type(output)}")
                return []
                 
            logger.debug(f"   Embedding dim: {len(query_embedding)}")
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            return []
        
        # ============================================================
        # SINGLE UNIFIED SEARCH (all content types)
        # ============================================================
        search_limit = top_k * 3
        
        try:
            unified_results = self.qdrant.search_unified(
                query_embedding=query_embedding,
                limit=search_limit,
                score_threshold=min_similarity,
                content_types=["blueprint", "evidence", "report", "biography", "skills"]
            )
            
            # Filter by candidate_ids if provided
            if candidate_ids:
                unified_results = [
                    r for r in unified_results 
                    if r.get('candidate_id') in candidate_ids
                ]
            
            logger.info(f"   Unified: {len(unified_results)} results")
            
        except Exception as e:
            logger.error(f"Unified search failed: {e}")
            return []
        
        # ============================================================
        # AGGREGATE SCORES PER CANDIDATE
        # ============================================================
        candidate_scores = self._aggregate_unified_results(unified_results)
        
        # Filter by minimum similarity
        filtered = [
            match for match in candidate_scores.values()
            if match.vector_score >= min_similarity
        ]
        
        # Sort and return top K
        filtered.sort(key=lambda x: x.vector_score, reverse=True)
        top_matches = filtered[:top_k]
        
        logger.info(f"✅ Found {len(top_matches)} candidates above threshold")
        if top_matches:
            logger.info(f"   Top: {top_matches[0].candidate_id} (score: {top_matches[0].vector_score:.2f})")
        
        return top_matches
    
    def _aggregate_unified_results(
        self,
        results: List[Dict[str, Any]]
    ) -> Dict[str, VectorMatch]:
        """
        Aggregate results from unified collection by content_type
        
        Each result has:
        - candidate_id
        - content_type: "blueprint" | "evidence" | "report" | "biography" | "skills"
        - score: float (similarity)
        - text: str (snippet)
        """
        candidate_matches: Dict[str, VectorMatch] = {}
        
        def get_match(c_id):
            if c_id not in candidate_matches:
                candidate_matches[c_id] = VectorMatch(candidate_id=c_id)
            return candidate_matches[c_id]
        
        # Process each result
        for result in results:
            cand_id = result.get('candidate_id')
            if not cand_id:
                continue
            
            content_type = result.get('content_type', '')
            score = result.get('score', 0.0)
            text = result.get('text', '')[:300]
            
            match = get_match(cand_id)
            
            # Map content_type to score field
            if content_type == 'blueprint':
                if score > match.blueprint_score:
                    match.blueprint_score = score
                    match.highlights['blueprints'] = text
                    if not match.best_match_type:
                        match.best_match_type = 'blueprint'
                        match.best_match_text = text
            
            elif content_type == 'evidence':
                if score > match.evidence_score:
                    match.evidence_score = score
                    match.highlights['evidence'] = text
            
            elif content_type == 'report':
                if score > match.report_score:
                    match.report_score = score
                    match.highlights['reports'] = text
            
            elif content_type == 'biography':
                if score > match.biography_score:
                    match.biography_score = score
                    match.highlights['biography'] = text
            
            elif content_type == 'skills':
                if score > match.skills_score:
                    match.skills_score = score
                    match.highlights['skills'] = text
        
        # Calculate weighted vector score for each candidate
        for match in candidate_matches.values():
            match.vector_score = (
                match.blueprint_score * self.WEIGHTS['blueprints'] +
                match.evidence_score * self.WEIGHTS['evidence'] +
                match.skills_score * self.WEIGHTS['skills'] +
                match.report_score * self.WEIGHTS['reports'] +
                match.biography_score * self.WEIGHTS['biography']
            )
            
            # Normalize to 0-100 scale
            match.vector_score = round(match.vector_score * 100, 2)
        
        return candidate_matches
    
    # ================================================================
    # HELPER METHODS FOR AGENTIC RANKER (backward compatible)
    # ================================================================
    
    def _search_blueprints(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search blueprints in unified collection"""
        return self._search_unified_by_type(
            query_embedding, 
            candidate_ids, 
            ["blueprint"], 
            limit
        )
    
    def _search_evidence(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search evidence in unified collection"""
        return self._search_unified_by_type(
            query_embedding, 
            candidate_ids, 
            ["evidence"], 
            limit
        )
    
    def _search_reports(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search reports in unified collection"""
        return self._search_unified_by_type(
            query_embedding, 
            candidate_ids, 
            ["report"], 
            limit
        )
    
    def _search_biography(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search biography in unified collection"""
        return self._search_unified_by_type(
            query_embedding, 
            candidate_ids, 
            ["biography"], 
            limit
        )
    
    def _search_skills(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search skills in unified collection"""
        return self._search_unified_by_type(
            query_embedding, 
            candidate_ids, 
            ["skills"], 
            limit
        )
    
    def _search_unified_by_type(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        content_types: List[str],
        limit: int
    ) -> List[Dict[str, Any]]:
        """
        Generic search in unified collection by content_type
        Used by agentic_ranker.py for tool calling
        """
        try:
            results = self.qdrant.search_unified(
                query_embedding=query_embedding,
                limit=limit,
                score_threshold=0.05,
                content_types=content_types
            )
            
            if candidate_ids:
                results = [r for r in results if r.get('candidate_id') in candidate_ids]
            
            return results
            
        except Exception as e:
            logger.error(f"Unified search failed for {content_types}: {e}")
            return []


# Convenience function
async def search(
    project_description: str,
    candidate_ids: Optional[List[str]] = None,
    top_k: int = 15,
    mode: str = 'fast',
    **kwargs
) -> List[VectorMatch]:
    """
    Async search wrapper
    
    Mode:
    - 'fast' (default): Basic semantic search
    """
    vs = VectorSearch()
    return await asyncio.to_thread(
        vs.search_similar_projects, 
        project_description, 
        candidate_ids, 
        top_k
    )