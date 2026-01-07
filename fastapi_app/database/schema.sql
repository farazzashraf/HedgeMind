-- ============================================================================
-- VETTED.AI DATABASE SCHEMA FOR SUPABASE
-- ============================================================================
-- Run this in Supabase SQL Editor to create all tables
-- Vector embeddings are stored separately in Qdrant
-- ============================================================================

-- ============================================================================
-- ENUM TYPES
-- ============================================================================

CREATE TYPE readiness_level AS ENUM ('ready', 'guidance_needed', 'not_ready', 'early_stage');
CREATE TYPE supervision_level AS ENUM ('independent', 'standard', 'active_mentorship', 'learning_focused');
CREATE TYPE portfolio_quality AS ENUM ('exceptional', 'strong', 'competent', 'junior', 'developing');
CREATE TYPE complexity_level AS ENUM ('simple', 'medium', 'complex');
CREATE TYPE independence_level AS ENUM ('fully_independent', 'minimal_guidance', 'needs_collaboration', 'requires_mentorship');

-- ============================================================================
-- CANDIDATES TABLE (Main table)
-- ============================================================================

CREATE TABLE candidates (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id VARCHAR(255) UNIQUE NOT NULL,
    
    -- Scores and Levels
    vetted_score INTEGER CHECK (vetted_score >= 0 AND vetted_score <= 100),
    readiness_level readiness_level,
    supervision_level supervision_level,
    portfolio_quality portfolio_quality,
    
    -- Professional Info
    ideal_team_role VARCHAR(255),
    years_of_experience INTEGER,
    has_leadership_experience BOOLEAN DEFAULT FALSE,
    communication_ready BOOLEAN DEFAULT FALSE,
    estimated_hourly_rate DECIMAL(10, 2),
    
    -- Text Fields
    client_match_profile TEXT,
    biography TEXT,
    final_report TEXT,
    
    -- Metadata
    project_count INTEGER DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Index for fast lookups
CREATE INDEX idx_candidates_vetted_score ON candidates(vetted_score DESC);
CREATE INDEX idx_candidates_readiness ON candidates(readiness_level);
CREATE INDEX idx_candidates_created ON candidates(created_at DESC);

-- ============================================================================
-- PROJECTS TABLE
-- ============================================================================

CREATE TABLE projects (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID REFERENCES candidates(id) ON DELETE CASCADE,
    project_id VARCHAR(255) NOT NULL,
    repo_url VARCHAR(500) NOT NULL,
    
    -- Analysis Results
    blueprint TEXT,
    evidence TEXT,
    report TEXT,
    
    -- Metadata
    files_analyzed TEXT[], -- Array of file paths
    analysis_metadata JSONB DEFAULT '{}',
    
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    
    UNIQUE(candidate_id, project_id)
);

CREATE INDEX idx_projects_candidate ON projects(candidate_id);

-- ============================================================================
-- TECH STACK TABLE (Many-to-Many)
-- ============================================================================

CREATE TABLE tech_stack (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID REFERENCES candidates(id) ON DELETE CASCADE,
    tech_name VARCHAR(100) NOT NULL,
    
    UNIQUE(candidate_id, tech_name)
);

CREATE INDEX idx_tech_stack_candidate ON tech_stack(candidate_id);
CREATE INDEX idx_tech_stack_name ON tech_stack(tech_name);

-- ============================================================================
-- FRAMEWORKS TABLE
-- ============================================================================

CREATE TABLE frameworks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID REFERENCES candidates(id) ON DELETE CASCADE,
    framework_name VARCHAR(100) NOT NULL,
    
    UNIQUE(candidate_id, framework_name)
);

CREATE INDEX idx_frameworks_candidate ON frameworks(candidate_id);
CREATE INDEX idx_frameworks_name ON frameworks(framework_name);

-- ============================================================================
-- DOMAINS TABLE
-- ============================================================================

CREATE TABLE domains (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID REFERENCES candidates(id) ON DELETE CASCADE,
    domain VARCHAR(100) NOT NULL,
    
    UNIQUE(candidate_id, domain)
);

CREATE INDEX idx_domains_candidate ON domains(candidate_id);
CREATE INDEX idx_domains_name ON domains(domain);

-- ============================================================================
-- FREELANCE OPPORTUNITIES TABLE
-- ============================================================================

CREATE TABLE freelance_opportunities (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID REFERENCES candidates(id) ON DELETE CASCADE,
    
    project_type VARCHAR(255) NOT NULL,
    description TEXT,
    complexity complexity_level,
    independence_level independence_level,
    estimated_delivery_capability TEXT,
    
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_freelance_candidate ON freelance_opportunities(candidate_id);
CREATE INDEX idx_freelance_complexity ON freelance_opportunities(complexity);
CREATE INDEX idx_freelance_independence ON freelance_opportunities(independence_level);

-- ============================================================================
-- BEST FOR PROJECTS TABLE
-- ============================================================================

CREATE TABLE best_for_projects (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID REFERENCES candidates(id) ON DELETE CASCADE,
    project_type VARCHAR(255) NOT NULL,
    
    UNIQUE(candidate_id, project_type)
);

CREATE INDEX idx_best_for_candidate ON best_for_projects(candidate_id);

-- ============================================================================
-- PRIMARY STRENGTHS TABLE
-- ============================================================================

CREATE TABLE primary_strengths (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID REFERENCES candidates(id) ON DELETE CASCADE,
    strength VARCHAR(500) NOT NULL,
    
    UNIQUE(candidate_id, strength)
);

CREATE INDEX idx_strengths_candidate ON primary_strengths(candidate_id);

-- ============================================================================
-- GROWTH AREAS TABLE
-- ============================================================================

CREATE TABLE growth_areas (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID REFERENCES candidates(id) ON DELETE CASCADE,
    growth_area VARCHAR(500) NOT NULL,
    
    UNIQUE(candidate_id, growth_area)
);

CREATE INDEX idx_growth_candidate ON growth_areas(candidate_id);

-- ============================================================================
-- RED FLAGS TABLE
-- ============================================================================

CREATE TABLE red_flags (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID REFERENCES candidates(id) ON DELETE CASCADE,
    red_flag TEXT NOT NULL,
    
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_red_flags_candidate ON red_flags(candidate_id);

-- ============================================================================
-- NOTE: Vector embeddings are stored in Qdrant (separate vector database)
-- ============================================================================
-- Collections in Qdrant:
--   - candidate_biographies: Candidate biography embeddings
--   - project_blueprints: Technical blueprint embeddings  
--   - project_evidence: Evidence analysis embeddings
--   - project_reports: Report embeddings
--   - candidate_skills: Combined skills for matching
-- ============================================================================

-- ============================================================================
-- HELPER FUNCTIONS
-- ============================================================================

-- Function to update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Trigger for candidates table
CREATE TRIGGER update_candidates_updated_at
    BEFORE UPDATE ON candidates
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- NOTE: Vector similarity search is handled by Qdrant
-- Use the qdrant_client.py for semantic search operations
-- ============================================================================

-- ============================================================================
-- VIEWS FOR EASY QUERYING
-- ============================================================================

-- Full candidate view with aggregated data
CREATE OR REPLACE VIEW candidate_full_profile AS
SELECT 
    c.*,
    COALESCE(
        (SELECT array_agg(ts.tech_name) FROM tech_stack ts WHERE ts.candidate_id = c.id),
        ARRAY[]::VARCHAR[]
    ) AS tech_stack_list,
    COALESCE(
        (SELECT array_agg(f.framework_name) FROM frameworks f WHERE f.candidate_id = c.id),
        ARRAY[]::VARCHAR[]
    ) AS frameworks_list,
    COALESCE(
        (SELECT array_agg(d.domain) FROM domains d WHERE d.candidate_id = c.id),
        ARRAY[]::VARCHAR[]
    ) AS domains_list,
    COALESCE(
        (SELECT array_agg(ps.strength) FROM primary_strengths ps WHERE ps.candidate_id = c.id),
        ARRAY[]::VARCHAR[]
    ) AS strengths_list,
    COALESCE(
        (SELECT array_agg(ga.growth_area) FROM growth_areas ga WHERE ga.candidate_id = c.id),
        ARRAY[]::VARCHAR[]
    ) AS growth_areas_list,
    COALESCE(
        (SELECT COUNT(*) FROM projects p WHERE p.candidate_id = c.id),
        0
    ) AS total_projects
FROM candidates c;

-- Freelance opportunities view
CREATE OR REPLACE VIEW candidate_opportunities AS
SELECT 
    c.candidate_id,
    c.vetted_score,
    c.readiness_level,
    fo.project_type,
    fo.description,
    fo.complexity,
    fo.independence_level
FROM candidates c
JOIN freelance_opportunities fo ON fo.candidate_id = c.id
ORDER BY c.vetted_score DESC;

-- ============================================================================
-- ROW LEVEL SECURITY (Optional - Enable if needed)
-- ============================================================================

-- ALTER TABLE candidates ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE projects ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE candidate_embeddings ENABLE ROW LEVEL SECURITY;

-- ============================================================================
-- SAMPLE QUERIES
-- ============================================================================

/*
-- Insert a candidate
INSERT INTO candidates (candidate_id, vetted_score, readiness_level, biography)
VALUES ('cand_001', 85, 'ready', 'Full-stack developer with 5 years experience...');

-- Get full candidate profile
SELECT * FROM candidate_full_profile WHERE candidate_id = 'cand_001';

-- Search candidates by tech stack
SELECT c.* FROM candidates c
JOIN tech_stack ts ON ts.candidate_id = c.id
WHERE ts.tech_name IN ('python', 'fastapi', 'react');

-- Find candidates ready for complex freelance work
SELECT * FROM candidate_opportunities
WHERE complexity = 'complex' AND independence_level = 'fully_independent';

-- For vector similarity search, use Qdrant:
-- from database.qdrant_client import get_qdrant_client
-- vector_db = get_qdrant_client()
-- results = vector_db.search_candidates_by_skills(query_embedding)
*/
