-- ============================================================================
-- VETTED.AI SIMPLIFIED SCHEMA
-- ============================================================================
-- SQL: Structured data only (scores, levels, comma-separated lists)
-- Qdrant: Unstructured data (biography, blueprints, evidence, reports, code)
-- ============================================================================

-- Drop old tables if migrating
-- DROP TABLE IF EXISTS red_flags, growth_areas, primary_strengths, best_for_projects, 
--                      freelance_opportunities, domains, frameworks, tech_stack, projects, candidates CASCADE;
-- DROP TYPE IF EXISTS readiness_level, supervision_level, portfolio_quality, complexity_level, independence_level CASCADE;

-- ============================================================================
-- ENUM TYPES
-- ============================================================================

CREATE TYPE readiness_level AS ENUM ('ready', 'guidance_needed', 'not_ready', 'early_stage');
CREATE TYPE supervision_level AS ENUM ('independent', 'standard', 'active_mentorship', 'learning_focused');
CREATE TYPE portfolio_quality AS ENUM ('exceptional', 'strong', 'competent', 'junior', 'developing');

-- ============================================================================
-- CANDIDATES TABLE (Single table with all structured data)
-- ============================================================================

CREATE TABLE candidates (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id VARCHAR(255) UNIQUE NOT NULL,
    
    -- Scores and Levels (from assessment)
    vetted_score INTEGER CHECK (vetted_score >= 0 AND vetted_score <= 100),
    readiness_level readiness_level,
    supervision_level supervision_level,
    portfolio_quality portfolio_quality,
    
    -- Professional Info (from assessment)
    estimated_hourly_rate DECIMAL(10, 2),
    
    -- Arrays (using PostgreSQL native arrays for precise search)
    tech_stack TEXT[],         -- ARRAY['Python', 'TensorFlow', 'React']
    frameworks TEXT[],         -- ARRAY['FastAPI', 'Django', 'Next.js']
    domains TEXT[],            -- ARRAY['Machine Learning', 'Web Development']
    best_for_projects TEXT[],  -- ARRAY['Backend APIs', 'ML pipelines']
    repo_urls TEXT[],          -- ARRAY['https://github.com/user/repo1', ...]
    
    -- Metadata
    project_count INTEGER DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Indexes for fast queries
CREATE INDEX idx_candidates_vetted_score ON candidates(vetted_score DESC);
CREATE INDEX idx_candidates_readiness ON candidates(readiness_level);
CREATE INDEX idx_candidates_created ON candidates(created_at DESC);

-- GIN indexes for fast array searches (critical for @> and && operators)
CREATE INDEX idx_candidates_tech_stack ON candidates USING GIN(tech_stack);
CREATE INDEX idx_candidates_frameworks ON candidates USING GIN(frameworks);
CREATE INDEX idx_candidates_domains ON candidates USING GIN(domains);
CREATE INDEX idx_candidates_best_for ON candidates USING GIN(best_for_projects);

-- ============================================================================
-- TRIGGER: Auto-update updated_at
-- ============================================================================

CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

CREATE TRIGGER update_candidates_updated_at
    BEFORE UPDATE ON candidates
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- QDRANT COLLECTIONS (Reference - managed by qdrant_client.py)
-- ============================================================================
-- 
-- 1. repository_documents
--    - Stores: Code files, READMEs, notebooks from repos
--    - Payload: candidate_id, project_id, file_path, file_type, is_code
--    - Use: Semantic code search, finding similar patterns
--
-- 2. candidate_biographies  
--    - Stores: Full biography text embeddings
--    - Payload: candidate_id, biography_text
--    - Use: Finding similar candidates by background
--
-- 3. project_blueprints
--    - Stores: Technical architecture analysis
--    - Payload: candidate_id, project_id, blueprint_text
--    - Use: Finding candidates with similar project structures
--
-- 4. project_evidence
--    - Stores: Code quality evidence and analysis
--    - Payload: candidate_id, project_id, evidence_text
--    - Use: Comparing coding patterns across candidates
--
-- 5. project_reports
--    - Stores: Final assessment reports per project
--    - Payload: candidate_id, project_id, report_text, vetted_score
--    - Use: Semantic search on assessments
--
-- 6. candidate_skills
--    - Stores: Combined skill embeddings for matching
--    - Payload: candidate_id, skills_text, tech_stack, domains
--    - Use: Job-candidate matching
--
-- ============================================================================

-- ============================================================================
-- SAMPLE QUERIES
-- ============================================================================

/*
-- Insert candidate (arrays as PostgreSQL arrays)
INSERT INTO candidates (
    candidate_id, vetted_score, readiness_level, supervision_level,
    tech_stack, frameworks, domains, primary_strengths, growth_areas,
    ideal_team_role, project_count, repo_urls
) VALUES (
    'cand_001', 85, 'ready', 'independent',
    ARRAY['Python', 'TensorFlow', 'React'],
    ARRAY['FastAPI', 'Django'],
    ARRAY['Machine Learning', 'Web Dev'],
    ARRAY['Clean code', 'Problem solving'],
    ARRAY['Testing', 'Documentation'],
    'Senior Backend Developer', 2,
    ARRAY['https://github.com/user/repo1', 'https://github.com/user/repo2']
);

-- Search by score
SELECT * FROM candidates WHERE vetted_score >= 80 ORDER BY vetted_score DESC;

-- Search by tech (PRECISE - won't match JavaScript when searching Java)
SELECT * FROM candidates WHERE tech_stack @> ARRAY['Python'];
SELECT * FROM candidates WHERE 'Java' = ANY(tech_stack);  -- Won't match JavaScript!

-- Search by multiple techs (must have ALL)
SELECT * FROM candidates WHERE tech_stack @> ARRAY['Python', 'React'];

-- Search by multiple techs (must have ANY)
SELECT * FROM candidates WHERE tech_stack && ARRAY['Python', 'Go', 'Rust'];

-- Search by domain
SELECT * FROM candidates WHERE domains @> ARRAY['Machine Learning'];

-- Get candidates ready for independent work
SELECT candidate_id, vetted_score, tech_stack, domains 
FROM candidates 
WHERE readiness_level = 'ready' AND supervision_level = 'independent'
ORDER BY vetted_score DESC;

-- Count candidates by tech
SELECT unnest(tech_stack) as tech, COUNT(*) 
FROM candidates 
GROUP BY tech 
ORDER BY count DESC;
*/
