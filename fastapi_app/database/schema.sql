create table public.candidates (
  id uuid not null,
  vetted_score integer null,
  readiness_level public.readiness_level null,
  supervision_level public.supervision_level null,
  portfolio_quality public.portfolio_quality null,
  estimated_hourly_rate numeric(10, 2) null,
  tech_stack text[] null,
  frameworks text[] null,
  domains text[] null,
  best_for_projects text[] null,
  repo_urls text[] null,
  project_count integer null default 0,
  created_at timestamp with time zone null default now(),
  updated_at timestamp with time zone null default now(),
  primary_strengths text[] null,
  is_available boolean null default true,
  employment_type text null default 'Freelance'::text,
  constraint candidates_pkey primary key (id),
  constraint candidates_id_fkey foreign KEY (id) references profiles_candidate (id) on delete CASCADE,
  constraint candidates_vetted_score_check check (
    (
      (vetted_score >= 0)
      and (vetted_score <= 100)
    )
  )
) TABLESPACE pg_default;

create index IF not exists idx_candidates_vetted_score on public.candidates using btree (vetted_score desc) TABLESPACE pg_default;

create index IF not exists idx_candidates_readiness on public.candidates using btree (readiness_level) TABLESPACE pg_default;

create index IF not exists idx_candidates_created on public.candidates using btree (created_at desc) TABLESPACE pg_default;

create index IF not exists idx_candidates_tech_stack on public.candidates using gin (tech_stack) TABLESPACE pg_default;

create index IF not exists idx_candidates_frameworks on public.candidates using gin (frameworks) TABLESPACE pg_default;

create index IF not exists idx_candidates_domains on public.candidates using gin (domains) TABLESPACE pg_default;

create index IF not exists idx_candidates_best_for on public.candidates using gin (best_for_projects) TABLESPACE pg_default;

create index IF not exists idx_candidates_primary_strengths on public.candidates using gin (primary_strengths) TABLESPACE pg_default;

create trigger update_candidates_updated_at BEFORE
update on candidates for EACH row
execute FUNCTION update_updated_at_column ();



create table public.job_candidates (
  id uuid not null default gen_random_uuid (),
  job_id uuid not null,
  candidate_id uuid not null,
  source text not null,
  ai_match_score integer null,
  match_reasoning text null,
  ai_matched_at timestamp with time zone null,
  developer_status text not null default 'pending'::text,
  developer_responded_at timestamp with time zone null,
  client_status text not null default 'new'::text,
  is_viewed_by_client boolean not null default false,
  client_reviewed_at timestamp with time zone null,
  created_at timestamp with time zone not null default now(),
  updated_at timestamp with time zone not null default now(),
  admin_approved boolean null default false,
  client_action text null,
  client_action_at timestamp with time zone null,
  interview_scheduled_at timestamp with time zone null,
  hire_status text null default 'pending'::text,
  candidate_response text null,
  candidate_response_at timestamp with time zone null,
  admin_hire_notified_at timestamp with time zone null,
  candidate_hire_notified_at timestamp with time zone null,
  is_job_deleted boolean null default false,
  constraint job_candidates_pkey primary key (id),
  constraint job_candidates_job_candidate_unique unique (job_id, candidate_id),
  constraint job_candidates_job_id_fkey foreign KEY (job_id) references jobs (id) on delete CASCADE,
  constraint job_candidates_candidate_id_fkey foreign KEY (candidate_id) references profiles_candidate (id) on delete CASCADE,
  constraint job_candidates_developer_status_check check (
    (
      developer_status = any (
        array[
          'new'::text,
          'pending_approval'::text,
          'pending'::text,
          'interested'::text,
          'accepted'::text,
          'accepted_by_developer'::text,
          'accepted_by_candidate'::text,
          'accepted_by_client'::text,
          'interview_scheduled'::text,
          'offer_sent'::text,
          'offer_made'::text,
          'hired'::text,
          'rejected'::text,
          'declined'::text
        ]
      )
    )
  ),
  constraint job_candidates_hire_status_check check (
    (
      hire_status = any (
        array[
          'pending'::text,
          'interview_scheduled'::text,
          'offer_made'::text,
          'accepted'::text,
          'declined'::text,
          'hired'::text
        ]
      )
    )
  ),
  constraint job_candidates_score_check check (
    (
      (ai_match_score >= 0)
      and (ai_match_score <= 100)
    )
  ),
  constraint job_candidates_source_check check (
    (
      source = any (
        array[
          'ai_match'::text,
          'self_applied'::text,
          'both'::text
        ]
      )
    )
  ),
  constraint job_candidates_candidate_response_check check (
    (
      candidate_response = any (array['accepted'::text, 'declined'::text])
    )
  ),
  constraint job_candidates_client_action_check check (
    (
      (client_action is null)
      or (
        client_action = any (
          array['interview_requested'::text, 'direct_hire'::text]
        )
      )
    )
  ),
  constraint job_candidates_client_status_check check (
    (
      client_status = any (
        array[
          'new'::text,
          'reviewed'::text,
          'shortlisted'::text,
          'rejected'::text,
          'hired'::text
        ]
      )
    )
  )
) TABLESPACE pg_default;

create index IF not exists idx_job_candidates_job_id on public.job_candidates using btree (job_id) TABLESPACE pg_default;

create index IF not exists idx_job_candidates_candidate_id on public.job_candidates using btree (candidate_id) TABLESPACE pg_default;

create index IF not exists idx_job_candidates_status on public.job_candidates using btree (job_id, client_status, developer_status) TABLESPACE pg_default;

create trigger update_job_candidates_updated_at BEFORE
update on job_candidates for EACH row
execute FUNCTION update_updated_at_column ();


create table public.jobs (
  id uuid not null default gen_random_uuid (),
  client_id uuid not null,
  title text not null,
  description text not null,
  min_vetted_score integer null default 80,
  status text null default 'open'::text,
  created_at timestamp with time zone not null default timezone ('utc'::text, now()),
  is_deleted boolean null default false,
  required_skills text[] null default '{}'::text[],
  required_domains text[] null default '{}'::text[],
  seniority_level text null default 'mid'::text,
  ai_matching_status text null default 'pending'::text,
  extracted_at timestamp with time zone null,
  ai_extraction_status text null default 'pending'::text,
  work_type text null,
  duration text null,
  budget_range text null,
  updated_at timestamp with time zone null default now(),
  constraint jobs_pkey primary key (id),
  constraint jobs_client_id_fkey foreign KEY (client_id) references profiles_clients (id),
  constraint jobs_ai_matching_status_check check (
    (
      ai_matching_status = any (
        array[
          'pending'::text,
          'processing'::text,
          'completed'::text,
          'failed'::text
        ]
      )
    )
  ),
  constraint jobs_status_check check (
    (
      status = any (
        array['open'::text, 'closed'::text, 'hired'::text]
      )
    )
  )
) TABLESPACE pg_default;

create trigger trg_sync_job_soft_delete
after
update OF is_deleted on jobs for EACH row
execute FUNCTION sync_job_soft_delete ();

create trigger update_jobs_updated_at BEFORE
update on jobs for EACH row
execute FUNCTION update_updated_at_column ();


create table public.messages (
  id uuid not null default extensions.uuid_generate_v4 (),
  match_id uuid null,
  sender_id uuid not null,
  receiver_id uuid not null,
  content text not null,
  ai_flagged boolean null default false,
  created_at timestamp with time zone null default timezone ('utc'::text, now()),
  is_read boolean null default false,
  constraint messages_pkey primary key (id),
  constraint messages_match_id_fkey foreign KEY (match_id) references job_candidates (id) on delete CASCADE
) TABLESPACE pg_default;


create table public.notifications (
  id uuid not null default gen_random_uuid (),
  user_id uuid not null,
  type text not null,
  title text not null,
  message text not null,
  metadata jsonb null default '{}'::jsonb,
  is_read boolean null default false,
  created_at timestamp with time zone null default now(),
  updated_at timestamp with time zone null default now(),
  link text null,
  constraint notifications_pkey primary key (id),
  constraint notifications_user_id_fkey foreign KEY (user_id) references auth.users (id) on delete CASCADE
) TABLESPACE pg_default;

create index IF not exists idx_notifications_user_id_is_read on public.notifications using btree (user_id, is_read) TABLESPACE pg_default;

create trigger update_notifications_updated_at BEFORE
update on notifications for EACH row
execute FUNCTION update_updated_at_column ();

create table public.profiles_admins (
  id uuid not null,
  email text null,
  first_name text null,
  last_name text null,
  role text not null default 'admin'::text,
  created_at timestamp with time zone not null default now(),
  updated_at timestamp with time zone not null default now(),
  constraint profiles_admins_pkey primary key (id),
  constraint profiles_admins_id_fkey foreign KEY (id) references auth.users (id) on delete CASCADE
) TABLESPACE pg_default;

create unique INDEX IF not exists idx_profiles_admins_email on public.profiles_admins using btree (lower(email)) TABLESPACE pg_default;

create trigger update_profiles_admins_updated_at BEFORE
update on profiles_admins for EACH row
execute FUNCTION update_updated_at_column ();

create table public.profiles_candidate (
  id uuid not null,
  email text null,
  first_name text null,
  last_name text null,
  location text null,
  designation text null,
  github_profile text null,
  vetted_score integer null default 0,
  tech_stack text[] null,
  readiness_level text null,
  created_at timestamp with time zone null default now(),
  hourly_rate numeric(10, 2) null,
  bio text null,
  availability text null,
  years_of_experience integer null,
  avatar_url text null,
  github_access_token text null,
  is_available boolean null default true,
  constraint profiles_candidate_pkey primary key (id),
  constraint profiles_candidate_id_fkey foreign KEY (id) references auth.users (id) on delete CASCADE
) TABLESPACE pg_default;

create table public.profiles_clients (
  id uuid not null,
  email text null,
  first_name text null,
  last_name text null,
  location text null,
  company_name text null,
  phone text null,
  created_at timestamp with time zone null default now(),
  constraint profiles_clients_pkey primary key (id),
  constraint profiles_clients_id_fkey foreign KEY (id) references auth.users (id) on delete CASCADE
) TABLESPACE pg_default;