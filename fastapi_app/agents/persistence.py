import logging
from .state import CandidateAssessmentState
from .utils import DATABASE_AVAILABLE

try:
    from database import get_supabase_client, get_qdrant_client
except ImportError:
    pass

try:
    from api.tools.embedder import get_embedder
except ImportError:
    pass

logger = logging.getLogger(__name__)

def persistence_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
    if not DATABASE_AVAILABLE:
        logger.warning("Persistence skipped: DATABASE NOT AVAILABLE")
        state.metadata["persistence_status"] = "skipped"
        return state

    logger.info("💾 Agent 6: Persistence - Saving SQL and Vectors")

    supabase_success = False
    qdrant_success = False
    errors = []

    try:
        db = get_supabase_client()
        vector_db = get_qdrant_client()

        try:
            embedder = get_embedder(embedder_type="ollama")
            logger.info("✅ Ollama Embedder loaded successfully")
        except Exception as e: 
            logger.error(f"❌ Ollama Embedder initialization failed: {e}")
            embedder = None

        # --- get_embedding_safe defined HERE first ---
        def get_embedding_safe(text_input):
            if not text_input or not str(text_input).strip():
                return None
            if not embedder:
                logger.error("⚠️ No Ollama embedder available for vector storage")
                return None
            try:
                prefixed_text = f"search_document: {text_input}"
                res = embedder(prefixed_text)
                if hasattr(res, 'data') and res.data and len(res.data) > 0:
                    return res.data[0].embedding if hasattr(res.data[0], 'embedding') else res.data[0]
                elif isinstance(res, list):
                    return res
            except Exception as e:
                logger.error(f"⚠️ Embedding failed: {e}")
            return None

        # --- PART 1: SUPABASE ---
        repo_urls = [p.repo_url for p in state.projects if p.repo_url]
        sql_data = {
            "id": state.candidate_id,
            "repo_urls": repo_urls,
            "project_count": len(state.projects),
            **state.encoded_data
        }
        try:
            db.create_candidate(sql_data)
            logger.info(f"   ✓ Supabase: Saved candidate {state.candidate_id}")
            supabase_success = True
        except Exception as e:
            error_msg = f"Supabase failed: {e}"
            logger.error(error_msg)
            errors.append(error_msg)

        # --- PART 2: VECTOR (Qdrant) ---
        try:
            # A. Biography
            bio_vec = get_embedding_safe(state.biography)
            if bio_vec:
                vector_db.store_biography(
                    candidate_id=state.candidate_id,
                    biography_text=state.biography,
                    embedding=bio_vec,
                    metadata={"score": state.encoded_data.get("vetted_score")}
                )
                vector_db.store_unified_profile(
                    candidate_id=state.candidate_id,
                    content_type="biography",
                    text=state.biography,
                    embedding=bio_vec,
                    vetted_score=state.encoded_data.get("vetted_score")
                )
                logger.info("   ✓ Qdrant: Stored Biography")

            # B. Projects (blueprint, evidence, report)
            for p in state.projects:
                if p.blueprint:
                    bp_vec = get_embedding_safe(p.blueprint)
                    if bp_vec:
                        vector_db.store_blueprint(
                            candidate_id=state.candidate_id,
                            project_id=p.project_id,
                            blueprint_text=p.blueprint,
                            embedding=bp_vec,
                            tech_stack=state.encoded_data.get("tech_stack")
                        )
                        vector_db.store_unified_profile(
                            candidate_id=state.candidate_id,
                            content_type="blueprint",
                            project_id=p.project_id,
                            text=p.blueprint,
                            embedding=bp_vec,
                            tech_stack=state.encoded_data.get("tech_stack"),
                            vetted_score=state.encoded_data.get("vetted_score")
                        )

                if p.evidence:
                    ev_vec = get_embedding_safe(p.evidence)
                    if ev_vec:
                        vector_db.store_evidence(
                            candidate_id=state.candidate_id,
                            project_id=p.project_id,
                            evidence_text=p.evidence,
                            embedding=ev_vec
                        )
                        vector_db.store_unified_profile(
                            candidate_id=state.candidate_id,
                            content_type="evidence",
                            project_id=p.project_id,
                            text=p.evidence,
                            embedding=ev_vec,
                            vetted_score=state.encoded_data.get("vetted_score")
                        )

                if p.report:
                    rpt_vec = get_embedding_safe(p.report)
                    if rpt_vec:
                        vector_db.store_report(
                            candidate_id=state.candidate_id,
                            project_id=p.project_id,
                            report_text=p.report,
                            embedding=rpt_vec,
                            vetted_score=state.encoded_data.get("vetted_score"),
                            readiness_level=state.encoded_data.get("readiness_level")
                        )
                        vector_db.store_unified_profile(
                            candidate_id=state.candidate_id,
                            content_type="report",
                            project_id=p.project_id,
                            text=p.report,
                            embedding=rpt_vec,
                            vetted_score=state.encoded_data.get("vetted_score")
                        )

            # C. Skills
            skills_text = "\n".join([
                f"Tech Stack: {', '.join(state.encoded_data.get('tech_stack', []))}",
                f"Domains: {', '.join(state.encoded_data.get('domains', []))}",
                f"Primary Strengths: {', '.join(state.encoded_data.get('primary_strengths', []))}",
                f"Best For: {', '.join(state.encoded_data.get('best_for_projects', []))}"
            ])
            skills_vec = get_embedding_safe(skills_text)
            if skills_vec:
                vector_db.store_skills(
                    candidate_id=state.candidate_id,
                    skills_text=skills_text,
                    embedding=skills_vec,
                    tech_stack=state.encoded_data.get("tech_stack"),
                    domains=state.encoded_data.get("domains"),
                    freelance_opportunities=state.encoded_data.get("best_for_projects", []),
                    vetted_score=state.encoded_data.get("vetted_score")
                )
                vector_db.store_unified_profile(
                    candidate_id=state.candidate_id,
                    content_type="skills",
                    text=skills_text,
                    embedding=skills_vec,
                    tech_stack=state.encoded_data.get("tech_stack"),
                    domains=state.encoded_data.get("domains"),
                    vetted_score=state.encoded_data.get("vetted_score")
                )
                logger.info("   ✓ Qdrant: Stored Skills")

            # D. ✅ Interview Questions — NOW in right place
            import json as _json
            interview_questions = state.metadata.get("interview_questions", [])
            if interview_questions:
                questions_text = _json.dumps(interview_questions, indent=2)
                questions_summary = "Interview questions: " + " | ".join([
                    q.get("question", "") for q in interview_questions
                ])
                questions_vec = get_embedding_safe(questions_summary)
                if questions_vec:
                    vector_db.store_unified_profile(
                        candidate_id=state.candidate_id,
                        content_type="interview_questions",
                        text=questions_text,
                        embedding=questions_vec,
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    logger.info(f"   ✓ Qdrant: Stored {len(interview_questions)} interview questions")

            # E. ✅ Red Flags — NOW in right place
            red_flags_text = state.metadata.get("red_flags_raw", "")
            if red_flags_text and red_flags_text.strip():
                flags_vec = get_embedding_safe(red_flags_text)
                if flags_vec:
                    vector_db.store_unified_profile(
                        candidate_id=state.candidate_id,
                        content_type="red_flags",
                        text=red_flags_text,
                        embedding=flags_vec,
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    logger.info("   ✓ Qdrant: Stored Red Flags")

            # F. ✅ Authenticity — NOW in right place
            authenticity_text = state.metadata.get("authenticity_raw", "")
            if authenticity_text and authenticity_text.strip():
                auth_vec = get_embedding_safe(authenticity_text)
                if auth_vec:
                    vector_db.store_unified_profile(
                        candidate_id=state.candidate_id,
                        content_type="authenticity",
                        text=authenticity_text,
                        embedding=auth_vec,
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    logger.info("   ✓ Qdrant: Stored Authenticity")

            qdrant_success = True

        except Exception as e:
            error_msg = f"Qdrant failed: {e}"
            logger.error(error_msg)
            errors.append(error_msg)

        # --- PART 3: FINAL STATUS ---
        if supabase_success and qdrant_success:
            state.metadata["persistence_status"] = "success"
            logger.info("✅ Persistence complete - All data saved")
        elif supabase_success or qdrant_success:
            state.metadata["persistence_status"] = "partial"
            logger.warning(f"⚠️ Persistence partial: {errors}")
        else:
            state.metadata["persistence_status"] = "error"
            logger.error("❌ Persistence failed completely")

    except Exception as e:
        logger.error(f"❌ Persistence Critical Fail: {e}")
        state.metadata["persistence_status"] = "error"

    return state
