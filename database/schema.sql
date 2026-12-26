-- Run this file in Supabase > SQL Editor. It is safe to run again: the
-- idempotent upgrade statements at the bottom also support an existing project.
-- The API uses the service-role key. RLS is enabled so direct anon access is blocked.

create extension if not exists pgcrypto;

create table if not exists teachers (
    id uuid primary key default gen_random_uuid(),
    name text not null,
    email text not null unique,
    password_hash text not null,
    created_at timestamptz not null default now()
);

create table if not exists students (
    id uuid primary key default gen_random_uuid(),
    name text not null,
    email text not null unique,
    password_hash text not null,
    consent_at timestamptz,
    liveness_direction text,
    liveness_started_at timestamptz,
    liveness_passed boolean,
    liveness_checked_at timestamptz,
    created_at timestamptz not null default now()
);

create table if not exists subjects (
    id uuid primary key default gen_random_uuid(),
    teacher_id uuid not null references teachers(id) on delete cascade,
    name text not null,
    code text not null unique,
    created_at timestamptz not null default now()
);

create table if not exists enrollments (
    id uuid primary key default gen_random_uuid(),
    subject_id uuid not null references subjects(id) on delete cascade,
    student_id uuid not null references students(id) on delete cascade,
    created_at timestamptz not null default now(),
    unique (subject_id, student_id)
);

-- One row per enrolment photo gives the matcher several references per student.
create table if not exists face_embeddings (
    id uuid primary key default gen_random_uuid(),
    student_id uuid not null references students(id) on delete cascade,
    embedding jsonb not null,
    created_at timestamptz not null default now()
);

create table if not exists sessions (
    id uuid primary key default gen_random_uuid(),
    subject_id uuid not null references subjects(id) on delete cascade,
    teacher_id uuid not null references teachers(id) on delete cascade,
    kind text not null default 'class_photo'
        check (kind in ('class_photo', 'live')),
    status text not null default 'processing'
        check (status in ('processing', 'awaiting_review', 'ready', 'open', 'closed', 'confirmed')),
    created_at timestamptz not null default now(),
    confirmed_at timestamptz
);

create table if not exists attendance (
    id uuid primary key default gen_random_uuid(),
    session_id uuid not null references sessions(id) on delete cascade,
    student_id uuid references students(id) on delete cascade,
    status text not null check (status in ('present', 'review', 'unknown', 'absent')),
    method text not null default 'class_photo'
        check (method in ('class_photo', 'live_camera')),
    score double precision,
    note text,
    crop_path text,
    created_at timestamptz not null default now(),
    unique (session_id, student_id)
);

create index if not exists enrollments_student_idx on enrollments(student_id);
create index if not exists face_embeddings_student_idx on face_embeddings(student_id);
create index if not exists sessions_subject_idx on sessions(subject_id);
create index if not exists sessions_status_idx on sessions(status);
create index if not exists attendance_session_idx on attendance(session_id);
create index if not exists attendance_student_idx on attendance(student_id);

-- Upgrades for databases created by the earlier version of this project.
alter table face_embeddings drop constraint if exists face_embeddings_student_id_key;

alter table sessions add column if not exists kind text not null default 'class_photo';
alter table sessions drop constraint if exists sessions_kind_check;
alter table sessions add constraint sessions_kind_check
    check (kind in ('class_photo', 'live'));
alter table sessions drop constraint if exists sessions_status_check;
alter table sessions add constraint sessions_status_check
    check (status in ('processing', 'awaiting_review', 'ready', 'open', 'closed', 'confirmed'));

alter table attendance add column if not exists method text not null default 'class_photo';
alter table attendance drop constraint if exists attendance_method_check;
alter table attendance add constraint attendance_method_check
    check (method in ('class_photo', 'live_camera'));

alter table teachers enable row level security;
alter table students enable row level security;
alter table subjects enable row level security;
alter table enrollments enable row level security;
alter table face_embeddings enable row level security;
alter table sessions enable row level security;
alter table attendance enable row level security;

-- No anon/authenticated policies are created. The API checks roles and uses
-- the service-role key only on the server. Never expose that key to the UI.
