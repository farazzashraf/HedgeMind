import os
import logging
import asyncio
import json
import re
import time
import traceback
import tempfile
from pathlib import Path
from typing import List, Optional
from openai import AsyncOpenAI
from .models import CandidateMatch, CompatibilityBrief

logger = logging.getLogger(__name__)

class SynthesisAgent:
    """
    Stage 3: Generates the 'Dossier'.
    Priority: Groq -> OpenRouter -> Local Ollama (Llama 3.1).
    """
    
    def __init__(self):
        self.clients = []
        
        # # 1. GROQ
        if os.getenv("GROQ_API_KEY"):
            self.clients.append({
                "name": "Groq (Llama-3.3)",
                "client": AsyncOpenAI(
                    api_key=os.getenv("GROQ_API_KEY"), 
                    base_url="https://api.groq.com/openai/v1"
                ),
                "model": "llama-3.3-70b-versatile"
            })

        # 2. OPENROUTER
        # if os.getenv("OPENROUTER_API_KEY"):
        #     self.clients.append({
        #         "name": "OpenRouter (GPT-OSS)",
        #         "client": AsyncOpenAI(
        #             api_key=os.getenv("OPENROUTER_API_KEY"), 
        #             base_url="https://openrouter.ai/api/v1"
        #         ),
        #         "model": "openai/gpt-oss-120b:free"
        #     })
            
        # 3. LOCAL OLLAMA - Consider using a model better at JSON
        # Alternative models that are better at structured output:
        # - "qwen2.5-coder:7b" (excellent for structured output)
        # - "mistral:7b" (good JSON compliance)
        # - "llama3.1:8b" (decent, current choice)
        # self.clients.append({
        #     "name": "Local Ollama",
        #     "client": AsyncOpenAI(
        #         api_key="ollama",
        #         base_url="http://localhost:11434/v1"
        #     ),
        #     "model": "deepseek-coder-v2"
        # })

    def _clean_json(self, raw_content: str) -> str:
        """Robust cleaning function to handle LLM output quirks."""
        # 1. Remove <think> tags
        content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL).strip()
        
        # 2. Remove Markdown code blocks (```json ... ```)
        content = re.sub(r'```json\s*', '', content)
        content = re.sub(r'```\s*', '', content)
        
        # 3. Find the actual JSON object (start at { end at })
        start_idx = content.find('{')
        end_idx = content.rfind('}')
        
        if start_idx != -1 and end_idx != -1:
            content = content[start_idx : end_idx + 1]
            
        return content.strip()

    def _attempt_json_repair(self, text: str, error_pos: Optional[int] = None) -> Optional[str]:
        """Enhanced JSON repair with aggressive fixing strategies.
        
        Attempts multiple repair strategies:
        1. Basic normalization (quotes, control chars)
        2. Remove comments
        3. Fix missing commas between properties
        4. Fix newlines inside string values
        5. Remove trailing commas
        6. Insert comma at error position if known
        7. Fix missing commas after closing brackets/braces
        """
        try:
            s = text
            if s is None:
                return None
            
            # Log snippet near error position if available
            if error_pos is not None and isinstance(error_pos, int):
                start_snip = max(0, error_pos - 80)
                end_snip = min(len(s), error_pos + 80)
                logger.debug(f"[Repair] Error at pos {error_pos}, snippet: {s[start_snip:end_snip]!r}")

            # 1. Normalize smart quotes and similar
            s = s.replace('"', '"').replace('"', '"').replace('„', '"')
            s = s.replace("'", "'").replace("'", "'")

            # 2. Remove non-printable/control chars (except newlines temporarily)
            s = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', s)

            # 3. Remove comments (// single line and /* */ multi-line)
            s = re.sub(r'//.*?$', '', s, flags=re.MULTILINE)
            s = re.sub(r'/\*.*?\*/', '', s, flags=re.DOTALL)

            # 4. Strip wrapping text before first JSON object/array and after last
            if '{' in s or '[' in s:
                first_brace = s.find('{')
                first_bracket = s.find('[')
                first = min([i for i in [first_brace, first_bracket] if i != -1] or [0])
                last_brace = s.rfind('}')
                last_bracket = s.rfind(']')
                last = max(last_brace, last_bracket)
                if first != -1 and last != -1 and last > first:
                    s = s[first:last+1]

            # 5. Fix missing commas between properties
            # Pattern: "key": "value" NEWLINE "nextkey" -> "key": "value", NEWLINE "nextkey"
            s = re.sub(r'("\s*)\s*\n\s*(")', r'\1,\n\2', s)
            
            # Also catch: "value" } -> "value" }  (no comma needed before closing brace)
            # But fix: "value" "nextkey" -> "value", "nextkey"
            s = re.sub(r'("\s*)\s+(")', r'\1, \2', s)

            # 6. Fix missing commas after closing brackets/braces
            # Pattern: ] "key" -> ], "key"
            s = re.sub(r'([\]}])\s+(")', r'\1, \2', s)
            
            # Pattern: } "key" -> }, "key"
            s = re.sub(r'(\})\s+(")', r'\1, \2', s)

            # 7. Collapse accidental '}{' runs into '},{'
            s = s.replace('}{', '},{')
            s = s.replace('][', '],[')

            # 8. Fix newlines inside string values (collapse to single line)
            # This is aggressive but necessary for LLM-generated multiline strings
            # Find all string values and collapse their internal newlines
            def collapse_string_newlines(match):
                string_content = match.group(1)
                # Replace newlines with spaces inside the string
                collapsed = string_content.replace('\n', ' ').replace('\r', ' ')
                # Remove excessive spaces
                collapsed = re.sub(r'\s+', ' ', collapsed)
                return f'"{collapsed}"'
            
            s = re.sub(r'"([^"]*)"', collapse_string_newlines, s)

            # 9. Remove trailing commas before closing braces/brackets
            s = re.sub(r',\s*([}\]])', r'\1', s)

            # 10. If we have error position, try inserting comma there
            if error_pos is not None and isinstance(error_pos, int) and 0 < error_pos < len(s):
                # Check if we need a comma at error position
                before_char = s[error_pos - 1] if error_pos > 0 else ''
                at_char = s[error_pos] if error_pos < len(s) else ''
                
                # If we have \" followed by \", likely missing comma
                if before_char == '"' and at_char == '"':
                    s = s[:error_pos] + ',' + s[error_pos:]
                    logger.debug(f"[Repair] Inserted comma at position {error_pos}")

            # 11. Final trim to nearest braces
            if '{' in s and '}' in s:
                s = s[s.find('{'):s.rfind('}')+1]

            # 12. Quick validation
            json.loads(s)
            logger.info(f"✅ JSON repair successful")
            return s
            
        except Exception as e:
            logger.debug(f"[Repair] Repair attempt failed: {e}")
            return None

    def _extract_fields_manually(self, text: str) -> Optional[dict]:
        """Fallback: Extract required fields using regex when JSON parsing fails completely."""
        try:
            logger.warning("[Fallback] Attempting manual field extraction via regex...")
            
            result = {}
            
            # Extract selection_rationale
            rationale_match = re.search(r'"selection_rationale"\s*:\s*"([^"]*)"', text, re.DOTALL)
            if rationale_match:
                result['selection_rationale'] = rationale_match.group(1).strip()
            else:
                result['selection_rationale'] = "Unable to extract rationale"
            
            # Extract arrays (tech_alignment, evidence_highlights, etc.)
            for field in ['tech_alignment', 'evidence_highlights', 'potential_challenges', 'suggested_questions']:
                # Try to match array pattern: "field": ["item1", "item2"]
                array_match = re.search(rf'"{field}"\s*:\s*\[(.*?)\]', text, re.DOTALL)
                if array_match:
                    items_str = array_match.group(1)
                    # Extract individual items
                    items = re.findall(r'"([^"]*)"', items_str)
                    result[field] = items
                else:
                    result[field] = []
            
            # Validate we got at least the required field
            if 'selection_rationale' in result:
                logger.warning(f"✅ Manual extraction succeeded with {len(result)} fields")
                return result
            
            return None
            
        except Exception as e:
            logger.error(f"[Fallback] Manual extraction failed: {e}")
            return None

    async def _try_generate(self, prompt: str) -> Optional[CompatibilityBrief]:
        for provider in self.clients:
            client = provider["client"]
            model = provider["model"]
            name = provider["name"]
            
            try:
                start_ts = time.time()
                logger.debug(f"[Synthesis] Calling {name} model={model} (prompt len={len(prompt)}).")
                response = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"}
                )
                elapsed = time.time() - start_ts
                
                # Attempt to access message content defensively
                try:
                    raw_content = response.choices[0].message.content
                except Exception:
                    raw_content = getattr(response, 'text', repr(response))
                
                logger.info(f"[Synthesis] {name} responded in {elapsed:.2f}s (raw len={len(raw_content) if raw_content is not None else 'N/A'})")
                
                # Save raw output for debugging
                try:
                    # Save to system temp
                    tmpdir = Path(tempfile.gettempdir()) / 'vetted_matching_debug'
                    tmpdir.mkdir(parents=True, exist_ok=True)
                    fname = tmpdir / f"resp_{int(time.time()*1000)}_{name.replace(' ','_')}.txt"
                    with open(fname, 'w', encoding='utf-8') as fh:
                        fh.write(str(raw_content))
                    logger.debug(f"[Synthesis] saved raw response to {fname}")
                    
                    # Also save to workspace logs
                    try:
                        repo_logs = Path(__file__).resolve().parents[2] / 'logs' / 'vetted_matching_debug'
                        repo_logs.mkdir(parents=True, exist_ok=True)
                        repo_fname = repo_logs / fname.name
                        with open(repo_fname, 'w', encoding='utf-8') as rfh:
                            rfh.write(str(raw_content))
                        logger.debug(f"[Synthesis] also saved raw response to workspace {repo_fname}")
                    except Exception as _ex2:
                        logger.debug(f"[Synthesis] failed to save workspace copy: {_ex2}")
                except Exception as _ex:
                    logger.debug(f"[Synthesis] failed to save raw response: {_ex}")

                # Log thoughts if present
                if "<think>" in raw_content:
                    thought_match = re.search(r'<think>(.*?)</think>', raw_content, re.DOTALL)
                    if thought_match:
                        thought_text = thought_match.group(1).strip()
                        logger.info(f"🧠 {name} Thinking:\n{thought_text[:300]}...\n")
                
                # Use the robust cleaning helper
                clean_content = self._clean_json(raw_content)
                
                # Primary parsing attempt
                try:
                    data = json.loads(clean_content)
                    logger.info(f"✅ Synthesis success with {name}")
                    return CompatibilityBrief(**data)
                    
                except json.JSONDecodeError as je:
                    pos = getattr(je, 'pos', None)
                    
                    # Enhanced error logging
                    logger.error(f"❌ JSON Parse Error in {name}: {je}")
                    
                    if pos and isinstance(pos, int):
                        # Show context around error position
                        snippet_start = max(0, pos - 100)
                        snippet_end = min(len(clean_content), pos + 100)
                        error_snippet = clean_content[snippet_start:snippet_end]
                        logger.error(f"   Error at position {pos}:")
                        logger.error(f"   Context: ...{error_snippet}...")
                        
                        # Also log the specific line mentioned in error
                        lines = clean_content.split('\n')
                        line_num = clean_content[:pos].count('\n') + 1
                        if 0 < line_num <= len(lines):
                            logger.error(f"   Line {line_num}: {lines[line_num - 1]}")
                            if line_num > 1:
                                logger.error(f"   Line {line_num - 1}: {lines[line_num - 2]}")
                    
                    # Save failed JSON for inspection
                    try:
                        failed_dir = Path(__file__).resolve().parents[2] / 'logs' / 'failed_json'
                        failed_dir.mkdir(parents=True, exist_ok=True)
                        failed_file = failed_dir / f"failed_{int(time.time()*1000)}.json"
                        with open(failed_file, 'w', encoding='utf-8') as f:
                            f.write(clean_content)
                        logger.error(f"   Failed JSON saved to: {failed_file}")
                    except Exception:
                        pass
                    
                    # Attempt 1: Heuristic repair with error position guidance
                    logger.warning("[Repair] Attempting heuristic JSON repair...")
                    repaired = self._attempt_json_repair(clean_content, pos)
                    if repaired:
                        try:
                            data = json.loads(repaired)
                            logger.info(f"✅ Synthesis repaired and succeeded with {name}")
                            return CompatibilityBrief(**data)
                        except Exception as e2:
                            logger.error(f"[Repair] Repaired JSON still invalid: {e2}")
                    
                    # Attempt 2: Try greedy JSON extraction
                    logger.warning("[Fallback] Attempting greedy JSON extraction...")
                    try:
                        match = re.search(r'\{.*\}', clean_content, re.DOTALL)
                        if match:
                            extracted = match.group(0)
                            data = json.loads(extracted)
                            logger.info(f"✅ Greedy extraction succeeded with {name}")
                            return CompatibilityBrief(**data)
                    except Exception as e3:
                        logger.error(f"[Fallback] Greedy extraction failed: {e3}")
                    
                    # Attempt 3: Try parsing as JSON Lines (JSONL)
                    logger.warning("[Fallback] Attempting JSONL parsing...")
                    try:
                        for line in clean_content.split('\n'):
                            line = line.strip()
                            if line.startswith('{'):
                                obj = json.loads(line)
                                if 'selection_rationale' in obj:
                                    logger.info(f"✅ JSONL parsing succeeded with {name}")
                                    return CompatibilityBrief(**obj)
                    except Exception as e4:
                        logger.error(f"[Fallback] JSONL parsing failed: {e4}")
                    
                    # Attempt 4: Manual field extraction (last resort)
                    extracted_data = self._extract_fields_manually(clean_content)
                    if extracted_data:
                        logger.warning(f"⚠️ Using manually extracted fields from {name}")
                        return CompatibilityBrief(**extracted_data)
                    
                    # All attempts failed - continue to next provider
                    logger.error(f"[Synthesis] All repair/fallback attempts failed for {name}")
                    continue
                
            except Exception as e:
                # Detailed exception logging
                tb = traceback.format_exc()
                logger.warning(f"⚠️ {name} failed for synthesis: {e}\n{tb}")
                # Continue to next provider
                continue 
        
        # All providers failed
        return None

    async def generate_brief(self, candidate: CandidateMatch, project_description: str) -> Optional[CompatibilityBrief]:
        evidence_context = ""
        if candidate.vector_highlights:
            for coll, snippet in candidate.vector_highlights.items():
                evidence_context += f"- [{coll.capitalize()}]: {snippet}\n"
        else:
            evidence_context = candidate.best_match_text or 'No direct evidence.'

        prompt = f"""
You are a hiring assistant. Analyze this candidate for the project.

PROJECT: {project_description}
CANDIDATE ID: {candidate.candidate_id}
SKILLS: {', '.join(candidate.tech_stack)}
EVIDENCE: {evidence_context}

Task: Create a Compatibility Brief JSON.

CRITICAL JSON REQUIREMENTS:
1. Output ONLY the JSON object - no text before or after
2. All string values must be on a SINGLE LINE (no newlines inside strings)
3. Use double quotes only, never single quotes
4. Every property except the last must end with a comma
5. Do not include comments in the JSON
6. Ensure all brackets and braces are properly closed
7. If you need to think, use <think> tags OUTSIDE the JSON (before or after)
8. Do not use trailing commas before closing braces

Required JSON structure:
{{
  "selection_rationale": "Brief single-line explanation here",
  "tech_alignment": ["skill1", "skill2"],
  "evidence_highlights": ["evidence1", "evidence2"],
  "potential_challenges": ["challenge1"],
  "suggested_questions": ["question1", "question2"]
}}

Output valid JSON only. No markdown. No conversational text.
"""

        result = await self._try_generate(prompt)
        
        if result:
            return result
        
        # Ultimate fallback if all providers and all repair attempts failed
        logger.error("❌ All synthesis attempts failed - returning empty brief")
        return CompatibilityBrief(
            selection_rationale="Synthesis unavailable. All LLM providers failed to generate valid output.",
            tech_alignment=[],
            evidence_highlights=[],
            potential_challenges=[],
            suggested_questions=[]
        )

    async def synthesize_batch(self, candidates: List[CandidateMatch], project_description: str) -> List[CandidateMatch]:
        tasks = [self.generate_brief(c, project_description) for c in candidates]
        briefs = await asyncio.gather(*tasks)
        for c, b in zip(candidates, briefs):
            c.brief = b
        return candidates