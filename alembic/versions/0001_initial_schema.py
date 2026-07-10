"""initial schema: auth tables + domain tables ported off Supabase

Revision ID: 0001
Revises:
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto;")

    # --- Enum types referenced by schema.sql but never defined there ---
    # Values must match the vocabularies produced by agents/encoder.py
    # (VALID_READINESS_LEVELS, VALID_SUPERVISION_LEVELS, VALID_PORTFOLIO_QUALITY),
    # since encoder output is written directly into these columns.
    op.execute(
        """
        CREATE TYPE public.readiness_level AS ENUM (
            'ready', 'guidance_needed', 'not_ready', 'early_stage'
        );
        CREATE TYPE public.supervision_level AS ENUM (
            'independent', 'standard', 'active_mentorship', 'learning_focused'
        );
        CREATE TYPE public.portfolio_quality AS ENUM (
            'exceptional', 'strong', 'competent', 'junior', 'developing'
        );
        """
    )

    # --- Trigger functions referenced by schema.sql but never defined there ---
    op.execute(
        """
        CREATE OR REPLACE FUNCTION public.update_updated_at_column()
        RETURNS TRIGGER AS $$
        BEGIN
            NEW.updated_at = now();
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;

        CREATE OR REPLACE FUNCTION public.sync_job_soft_delete()
        RETURNS TRIGGER AS $$
        BEGIN
            UPDATE public.job_candidates
            SET is_job_deleted = NEW.is_deleted
            WHERE job_id = NEW.id;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )

    # --- Auth tables (replace Supabase auth.users) ---
    op.execute(
        """
        CREATE TABLE public.users (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            email text NOT NULL,
            password_hash text NOT NULL,
            role text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT users_pkey PRIMARY KEY (id),
            CONSTRAINT users_email_key UNIQUE (email),
            CONSTRAINT users_role_check CHECK (
                role = ANY (ARRAY['developer'::text, 'client'::text, 'admin'::text])
            )
        );
        CREATE INDEX ix_users_email ON public.users (email);

        CREATE TABLE public.refresh_tokens (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            user_id uuid NOT NULL,
            token_hash text NOT NULL,
            expires_at timestamptz NOT NULL,
            revoked boolean NOT NULL DEFAULT false,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT refresh_tokens_pkey PRIMARY KEY (id),
            CONSTRAINT refresh_tokens_user_id_fkey FOREIGN KEY (user_id)
                REFERENCES public.users (id) ON DELETE CASCADE
        );
        CREATE INDEX ix_refresh_tokens_user_id ON public.refresh_tokens (user_id);
        CREATE INDEX ix_refresh_tokens_token_hash ON public.refresh_tokens (token_hash);
        """
    )

    # --- Profile tables (auth.users -> users) ---
    op.execute(
        """
        CREATE TABLE public.profiles_candidate (
            id uuid NOT NULL,
            email text NULL,
            first_name text NULL,
            last_name text NULL,
            location text NULL,
            designation text NULL,
            github_profile text NULL,
            vetted_score integer NULL DEFAULT 0,
            tech_stack text[] NULL,
            readiness_level text NULL,
            created_at timestamptz NULL DEFAULT now(),
            hourly_rate numeric(10, 2) NULL,
            bio text NULL,
            availability text NULL,
            years_of_experience integer NULL,
            avatar_url text NULL,
            github_access_token text NULL,
            is_available boolean NULL DEFAULT true,
            CONSTRAINT profiles_candidate_pkey PRIMARY KEY (id),
            CONSTRAINT profiles_candidate_id_fkey FOREIGN KEY (id)
                REFERENCES public.users (id) ON DELETE CASCADE
        );

        CREATE TABLE public.profiles_clients (
            id uuid NOT NULL,
            email text NULL,
            first_name text NULL,
            last_name text NULL,
            location text NULL,
            company_name text NULL,
            phone text NULL,
            created_at timestamptz NULL DEFAULT now(),
            CONSTRAINT profiles_clients_pkey PRIMARY KEY (id),
            CONSTRAINT profiles_clients_id_fkey FOREIGN KEY (id)
                REFERENCES public.users (id) ON DELETE CASCADE
        );

        CREATE TABLE public.profiles_admins (
            id uuid NOT NULL,
            email text NULL,
            first_name text NULL,
            last_name text NULL,
            role text NOT NULL DEFAULT 'admin'::text,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT profiles_admins_pkey PRIMARY KEY (id),
            CONSTRAINT profiles_admins_id_fkey FOREIGN KEY (id)
                REFERENCES public.users (id) ON DELETE CASCADE
        );
        CREATE UNIQUE INDEX idx_profiles_admins_email
            ON public.profiles_admins USING btree (lower(email));
        CREATE TRIGGER update_profiles_admins_updated_at BEFORE UPDATE
            ON public.profiles_admins FOR EACH ROW
            EXECUTE FUNCTION public.update_updated_at_column();
        """
    )

    # --- candidates ---
    op.execute(
        """
        CREATE TABLE public.candidates (
            id uuid NOT NULL,
            vetted_score integer NULL,
            readiness_level public.readiness_level NULL,
            supervision_level public.supervision_level NULL,
            portfolio_quality public.portfolio_quality NULL,
            estimated_hourly_rate numeric(10, 2) NULL,
            tech_stack text[] NULL,
            frameworks text[] NULL,
            domains text[] NULL,
            best_for_projects text[] NULL,
            repo_urls text[] NULL,
            project_count integer NULL DEFAULT 0,
            created_at timestamptz NULL DEFAULT now(),
            updated_at timestamptz NULL DEFAULT now(),
            primary_strengths text[] NULL,
            is_available boolean NULL DEFAULT true,
            employment_type text NULL DEFAULT 'Freelance'::text,
            CONSTRAINT candidates_pkey PRIMARY KEY (id),
            CONSTRAINT candidates_id_fkey FOREIGN KEY (id)
                REFERENCES public.profiles_candidate (id) ON DELETE CASCADE,
            CONSTRAINT candidates_vetted_score_check CHECK (
                vetted_score >= 0 AND vetted_score <= 100
            )
        );
        CREATE INDEX idx_candidates_vetted_score ON public.candidates USING btree (vetted_score DESC);
        CREATE INDEX idx_candidates_readiness ON public.candidates USING btree (readiness_level);
        CREATE INDEX idx_candidates_created ON public.candidates USING btree (created_at DESC);
        CREATE INDEX idx_candidates_tech_stack ON public.candidates USING gin (tech_stack);
        CREATE INDEX idx_candidates_frameworks ON public.candidates USING gin (frameworks);
        CREATE INDEX idx_candidates_domains ON public.candidates USING gin (domains);
        CREATE INDEX idx_candidates_best_for ON public.candidates USING gin (best_for_projects);
        CREATE INDEX idx_candidates_primary_strengths ON public.candidates USING gin (primary_strengths);
        CREATE TRIGGER update_candidates_updated_at BEFORE UPDATE
            ON public.candidates FOR EACH ROW
            EXECUTE FUNCTION public.update_updated_at_column();
        """
    )

    # --- jobs ---
    op.execute(
        """
        CREATE TABLE public.jobs (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            client_id uuid NOT NULL,
            title text NOT NULL,
            description text NOT NULL,
            min_vetted_score integer NULL DEFAULT 80,
            status text NULL DEFAULT 'open'::text,
            created_at timestamptz NOT NULL DEFAULT timezone('utc'::text, now()),
            is_deleted boolean NULL DEFAULT false,
            required_skills text[] NULL DEFAULT '{}'::text[],
            required_domains text[] NULL DEFAULT '{}'::text[],
            seniority_level text NULL DEFAULT 'mid'::text,
            ai_matching_status text NULL DEFAULT 'pending'::text,
            extracted_at timestamptz NULL,
            ai_extraction_status text NULL DEFAULT 'pending'::text,
            work_type text NULL,
            duration text NULL,
            budget_range text NULL,
            updated_at timestamptz NULL DEFAULT now(),
            CONSTRAINT jobs_pkey PRIMARY KEY (id),
            CONSTRAINT jobs_client_id_fkey FOREIGN KEY (client_id)
                REFERENCES public.profiles_clients (id),
            CONSTRAINT jobs_ai_matching_status_check CHECK (
                ai_matching_status = ANY (ARRAY['pending'::text, 'processing'::text,
                                                'completed'::text, 'failed'::text])
            ),
            CONSTRAINT jobs_status_check CHECK (
                status = ANY (ARRAY['open'::text, 'closed'::text, 'hired'::text])
            )
        );
        CREATE TRIGGER update_jobs_updated_at BEFORE UPDATE
            ON public.jobs FOR EACH ROW
            EXECUTE FUNCTION public.update_updated_at_column();
        """
    )

    # --- job_candidates (trigger sync_job_soft_delete added after this table exists) ---
    op.execute(
        """
        CREATE TABLE public.job_candidates (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            job_id uuid NOT NULL,
            candidate_id uuid NOT NULL,
            source text NOT NULL,
            ai_match_score integer NULL,
            match_reasoning text NULL,
            ai_matched_at timestamptz NULL,
            developer_status text NOT NULL DEFAULT 'pending'::text,
            developer_responded_at timestamptz NULL,
            client_status text NOT NULL DEFAULT 'new'::text,
            is_viewed_by_client boolean NOT NULL DEFAULT false,
            client_reviewed_at timestamptz NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            admin_approved boolean NULL DEFAULT false,
            client_action text NULL,
            client_action_at timestamptz NULL,
            interview_scheduled_at timestamptz NULL,
            hire_status text NULL DEFAULT 'pending'::text,
            candidate_response text NULL,
            candidate_response_at timestamptz NULL,
            admin_hire_notified_at timestamptz NULL,
            candidate_hire_notified_at timestamptz NULL,
            is_job_deleted boolean NULL DEFAULT false,
            CONSTRAINT job_candidates_pkey PRIMARY KEY (id),
            CONSTRAINT job_candidates_job_candidate_unique UNIQUE (job_id, candidate_id),
            CONSTRAINT job_candidates_job_id_fkey FOREIGN KEY (job_id)
                REFERENCES public.jobs (id) ON DELETE CASCADE,
            CONSTRAINT job_candidates_candidate_id_fkey FOREIGN KEY (candidate_id)
                REFERENCES public.profiles_candidate (id) ON DELETE CASCADE,
            CONSTRAINT job_candidates_developer_status_check CHECK (
                developer_status = ANY (ARRAY['new'::text, 'pending_approval'::text,
                    'pending'::text, 'interested'::text, 'accepted'::text,
                    'accepted_by_developer'::text, 'accepted_by_candidate'::text,
                    'accepted_by_client'::text, 'interview_scheduled'::text,
                    'offer_sent'::text, 'offer_made'::text, 'hired'::text,
                    'rejected'::text, 'declined'::text])
            ),
            CONSTRAINT job_candidates_hire_status_check CHECK (
                hire_status = ANY (ARRAY['pending'::text, 'interview_scheduled'::text,
                    'offer_made'::text, 'accepted'::text, 'declined'::text, 'hired'::text])
            ),
            CONSTRAINT job_candidates_score_check CHECK (
                ai_match_score >= 0 AND ai_match_score <= 100
            ),
            CONSTRAINT job_candidates_source_check CHECK (
                source = ANY (ARRAY['ai_match'::text, 'self_applied'::text, 'both'::text])
            ),
            CONSTRAINT job_candidates_candidate_response_check CHECK (
                candidate_response = ANY (ARRAY['accepted'::text, 'declined'::text])
            ),
            CONSTRAINT job_candidates_client_action_check CHECK (
                client_action IS NULL OR client_action = ANY (
                    ARRAY['interview_requested'::text, 'direct_hire'::text])
            ),
            CONSTRAINT job_candidates_client_status_check CHECK (
                client_status = ANY (ARRAY['new'::text, 'reviewed'::text,
                    'shortlisted'::text, 'rejected'::text, 'hired'::text])
            )
        );
        CREATE INDEX idx_job_candidates_job_id ON public.job_candidates USING btree (job_id);
        CREATE INDEX idx_job_candidates_candidate_id ON public.job_candidates USING btree (candidate_id);
        CREATE INDEX idx_job_candidates_status
            ON public.job_candidates USING btree (job_id, client_status, developer_status);
        CREATE TRIGGER update_job_candidates_updated_at BEFORE UPDATE
            ON public.job_candidates FOR EACH ROW
            EXECUTE FUNCTION public.update_updated_at_column();

        CREATE TRIGGER trg_sync_job_soft_delete AFTER UPDATE OF is_deleted
            ON public.jobs FOR EACH ROW
            EXECUTE FUNCTION public.sync_job_soft_delete();
        """
    )

    # --- messages + notifications ---
    op.execute(
        """
        CREATE TABLE public.messages (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            match_id uuid NULL,
            sender_id uuid NOT NULL,
            receiver_id uuid NOT NULL,
            content text NOT NULL,
            ai_flagged boolean NULL DEFAULT false,
            created_at timestamptz NULL DEFAULT timezone('utc'::text, now()),
            is_read boolean NULL DEFAULT false,
            CONSTRAINT messages_pkey PRIMARY KEY (id),
            CONSTRAINT messages_match_id_fkey FOREIGN KEY (match_id)
                REFERENCES public.job_candidates (id) ON DELETE CASCADE
        );

        CREATE TABLE public.notifications (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            user_id uuid NOT NULL,
            type text NOT NULL,
            title text NOT NULL,
            message text NOT NULL,
            metadata jsonb NULL DEFAULT '{}'::jsonb,
            is_read boolean NULL DEFAULT false,
            created_at timestamptz NULL DEFAULT now(),
            updated_at timestamptz NULL DEFAULT now(),
            link text NULL,
            CONSTRAINT notifications_pkey PRIMARY KEY (id),
            CONSTRAINT notifications_user_id_fkey FOREIGN KEY (user_id)
                REFERENCES public.users (id) ON DELETE CASCADE
        );
        CREATE INDEX idx_notifications_user_id_is_read
            ON public.notifications USING btree (user_id, is_read);
        CREATE TRIGGER update_notifications_updated_at BEFORE UPDATE
            ON public.notifications FOR EACH ROW
            EXECUTE FUNCTION public.update_updated_at_column();
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP TABLE IF EXISTS public.notifications CASCADE;
        DROP TABLE IF EXISTS public.messages CASCADE;
        DROP TABLE IF EXISTS public.job_candidates CASCADE;
        DROP TABLE IF EXISTS public.jobs CASCADE;
        DROP TABLE IF EXISTS public.candidates CASCADE;
        DROP TABLE IF EXISTS public.profiles_admins CASCADE;
        DROP TABLE IF EXISTS public.profiles_clients CASCADE;
        DROP TABLE IF EXISTS public.profiles_candidate CASCADE;
        DROP TABLE IF EXISTS public.refresh_tokens CASCADE;
        DROP TABLE IF EXISTS public.users CASCADE;
        DROP FUNCTION IF EXISTS public.sync_job_soft_delete() CASCADE;
        DROP FUNCTION IF EXISTS public.update_updated_at_column() CASCADE;
        DROP TYPE IF EXISTS public.portfolio_quality;
        DROP TYPE IF EXISTS public.supervision_level;
        DROP TYPE IF EXISTS public.readiness_level;
        """
    )
