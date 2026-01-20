"""
Simple categorizer for candidates after vector explain.
Computes skill_match, experience_match, role_fit, gaps_penalty and sets combined_score
on CandidateMatch objects so downstream reasoning can use them.
"""
from typing import List, Dict, Any
from .models import CandidateMatch


def categorize_candidates(candidates: List[CandidateMatch], requirements: Dict[str, Any]) -> List[CandidateMatch]:
    """Annotate and score candidates in-place and return the list.

    requirements: { 'tech_stack': [...], 'domains': [...], 'complexity': 'Senior' }
    """
    req_skills = set([s.lower() for s in requirements.get('tech_stack', [])])
    req_domains = set([d.lower() for d in requirements.get('domains', [])])

    for c in candidates:
        # Skill match: ratio of required skills found in candidate.tech_stack
        cand_skills = set([s.lower() for s in (c.tech_stack or [])])
        if req_skills:
            matched_required = len(req_skills & cand_skills)
            skill_match_ratio = matched_required / max(1, len(req_skills))
        else:
            skill_match_ratio = 0.0

        skill_match = round(100 * (0.6 * skill_match_ratio + 0.4 * min(1.0, len(cand_skills) / 10)), 2)

        # Experience match: use vetted_score and project_count
        exp_from_vetted = (c.vetted_score or 0) / 100.0  # 0-1
        exp_from_projects = min(1.0, (c.project_count or 0) / 10.0)
        experience_match = round(100 * (0.6 * exp_from_vetted + 0.4 * exp_from_projects), 2)

        # Role fit: simple heuristic based on readiness_level and domain overlap
        readiness = (c.readiness_level or 'Unknown').lower()
        readiness_score = 1.0 if 'ready' in readiness or 'senior' in readiness else (0.7 if 'mid' in readiness else 0.4)
        domain_overlap = 0.0
        if req_domains and (c.domains or []):
            cand_domains = set([d.lower() for d in c.domains])
            domain_overlap = len(req_domains & cand_domains) / max(1, len(req_domains))
        role_fit = round(100 * (0.7 * readiness_score + 0.3 * domain_overlap), 2)

        # Gaps penalty: count missing required skills
        missing_required = max(0, len(req_skills - cand_skills))
        gaps_penalty = min(30, missing_required * 10)

        # Aggregate
        aggregate = round(0.5 * skill_match + 0.3 * experience_match + 0.2 * role_fit - 0.05 * gaps_penalty, 2)
        aggregate = max(0, min(100, aggregate))

        # Attach results
        c.combined_score = aggregate
        # Ensure vector_score remains in 0-100 range
        try:
            c.vector_score = float(getattr(c, 'vector_score', 0.0))
        except Exception:
            c.vector_score = 0.0

        # Put categorization summary into reasoning_debate for visibility
        c.reasoning_debate = c.reasoning_debate or {}
        c.reasoning_debate['categorization'] = {
            'skill_match': skill_match,
            'experience_match': experience_match,
            'role_fit': role_fit,
            'gaps_penalty': gaps_penalty,
            'aggregate': aggregate
        }

    return candidates
