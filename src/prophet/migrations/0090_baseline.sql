-- The whole schema of Prophet 1.0.0, with the first skills and chats.
--
-- The 90 migrations that built this schema step by step are in the archived
-- repository Prophet_v2. A database they built already has all of this, so
-- `prophet migrate` counts this file as applied there (prophet/migrate.py).
-- New changes go into new files after this one, never into this one.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE conversations (
    id bigserial,
    title text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT conversations_pkey PRIMARY KEY (id)
);

CREATE TABLE projects (
    id bigserial,
    conversation_id bigint NOT NULL,
    name text NOT NULL,
    description text DEFAULT ''::text NOT NULL,
    notes text DEFAULT ''::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    models jsonb DEFAULT '{}'::jsonb NOT NULL,
    default_kind text DEFAULT 'analysis'::text NOT NULL,
    position integer,
    CONSTRAINT projects_pkey PRIMARY KEY (id),
    CONSTRAINT projects_conversation_id_key UNIQUE (conversation_id),
    CONSTRAINT projects_name_key UNIQUE (name),
    CONSTRAINT projects_default_kind_check CHECK ((default_kind = ANY (ARRAY['auto'::text, 'analysis'::text, 'general'::text]))),
    CONSTRAINT projects_name_check CHECK (((length(name) >= 1) AND (length(name) <= 80))),
    CONSTRAINT projects_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES conversations(id)
);

CREATE TABLE agents (
    id bigserial,
    name text NOT NULL,
    project_id bigint NOT NULL,
    description text DEFAULT ''::text NOT NULL,
    mode text DEFAULT 'shadow'::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    read_files boolean DEFAULT false NOT NULL,
    write_files boolean DEFAULT false NOT NULL,
    show_stages boolean DEFAULT false NOT NULL,
    model text,
    commands text DEFAULT 'ask'::text NOT NULL,
    CONSTRAINT agents_pkey PRIMARY KEY (id),
    CONSTRAINT agents_name_key UNIQUE (name),
    CONSTRAINT agents_commands_check CHECK ((commands = ANY (ARRAY['off'::text, 'ask'::text, 'on'::text]))),
    CONSTRAINT agents_mode_check CHECK ((mode = ANY (ARRAY['off'::text, 'shadow'::text, 'live'::text]))),
    CONSTRAINT agents_name_check CHECK (((length(name) >= 1) AND (length(name) <= 60))),
    CONSTRAINT agents_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id)
);

CREATE TABLE agent_cases (
    id bigserial,
    agent_id bigint NOT NULL,
    status text NOT NULL,
    shadow boolean NOT NULL,
    stage integer DEFAULT 1 NOT NULL,
    started_by text NOT NULL,
    note text DEFAULT ''::text NOT NULL,
    conversation_id bigint NOT NULL,
    error text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    telegram boolean DEFAULT false NOT NULL,
    round integer DEFAULT 1 NOT NULL,
    round_started_at timestamp with time zone,
    woken_by bigint,
    chain integer DEFAULT 0 NOT NULL,
    seen_at timestamp with time zone,
    CONSTRAINT agent_cases_pkey PRIMARY KEY (id),
    CONSTRAINT agent_cases_started_by_check CHECK ((started_by = ANY (ARRAY['owner'::text, 'schedule'::text, 'event'::text, 'agent'::text]))),
    CONSTRAINT agent_cases_status_check CHECK ((status = ANY (ARRAY['running'::text, 'done'::text, 'failed'::text, 'cancelled'::text]))),
    CONSTRAINT agent_cases_agent_id_fkey FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE,
    CONSTRAINT agent_cases_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES conversations(id),
    CONSTRAINT agent_cases_woken_by_fkey FOREIGN KEY (woken_by) REFERENCES agent_cases(id) ON DELETE SET NULL
);
CREATE INDEX agent_cases_agent ON agent_cases USING btree (agent_id, id DESC);
CREATE UNIQUE INDEX agent_cases_one_running ON agent_cases USING btree (agent_id) WHERE (status = 'running'::text);

CREATE TABLE runs (
    id bigserial,
    conversation_id bigint NOT NULL,
    status text NOT NULL,
    stop_requested boolean DEFAULT false NOT NULL,
    model text NOT NULL,
    state jsonb NOT NULL,
    steps integer DEFAULT 0 NOT NULL,
    error text,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    project_id bigint,
    CONSTRAINT runs_pkey PRIMARY KEY (id),
    CONSTRAINT runs_status_check CHECK ((status = ANY (ARRAY['running'::text, 'paused'::text, 'waiting'::text, 'done'::text, 'failed'::text, 'cancelled'::text]))),
    CONSTRAINT runs_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES conversations(id),
    CONSTRAINT runs_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id)
);
CREATE INDEX runs_started ON runs USING btree (started_at DESC);

CREATE TABLE goals (
    id bigserial,
    project_id bigint NOT NULL,
    goal text NOT NULL,
    criterion text DEFAULT ''::text NOT NULL,
    search_from date NOT NULL,
    search_to date NOT NULL,
    holdout_from date NOT NULL,
    holdout_to date NOT NULL,
    status text NOT NULL,
    passport text,
    conversation_id bigint NOT NULL,
    generator_run_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    closed_at timestamp with time zone,
    passport_task_id bigint,
    seen_at timestamp with time zone,
    next_round_at timestamp with time zone,
    CONSTRAINT goals_pkey PRIMARY KEY (id),
    CONSTRAINT goals_check CHECK (((search_from <= search_to) AND (holdout_from <= holdout_to))),
    CONSTRAINT goals_check1 CHECK (((holdout_to < search_from) OR (search_to < holdout_from))),
    CONSTRAINT goals_status_check CHECK ((status = ANY (ARRAY['active'::text, 'paused'::text, 'closed'::text]))),
    CONSTRAINT goals_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES conversations(id),
    CONSTRAINT goals_generator_run_id_fkey FOREIGN KEY (generator_run_id) REFERENCES runs(id),
    CONSTRAINT goals_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id)
);
CREATE UNIQUE INDEX goals_one_open ON goals USING btree ((true)) WHERE (status <> 'closed'::text);

CREATE TABLE tasks (
    id bigserial,
    goal text NOT NULL,
    status text NOT NULL,
    conversation_id bigint NOT NULL,
    report text,
    error text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    project_id bigint,
    goal_id bigint,
    goal_role text,
    seen_at timestamp with time zone,
    kind text DEFAULT 'analysis'::text NOT NULL,
    kind_reason text,
    inventory jsonb,
    files jsonb,
    form jsonb,
    again_of bigint,
    case_id bigint,
    corrections jsonb DEFAULT '[]'::jsonb NOT NULL,
    CONSTRAINT tasks_pkey PRIMARY KEY (id),
    CONSTRAINT tasks_goal_role_check CHECK ((goal_role = ANY (ARRAY['passport'::text, 'search'::text, 'judge'::text]))),
    CONSTRAINT tasks_kind_check CHECK ((kind = ANY (ARRAY['analysis'::text, 'general'::text, 'swarm'::text]))),
    CONSTRAINT tasks_status_check CHECK ((status = ANY (ARRAY['running'::text, 'interrupted'::text, 'done'::text, 'failed'::text, 'cancelled'::text]))),
    CONSTRAINT tasks_again_of_fkey FOREIGN KEY (again_of) REFERENCES tasks(id) ON DELETE SET NULL,
    CONSTRAINT tasks_case_id_fkey FOREIGN KEY (case_id) REFERENCES agent_cases(id) ON DELETE SET NULL,
    CONSTRAINT tasks_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES conversations(id),
    CONSTRAINT tasks_goal_id_fkey FOREIGN KEY (goal_id) REFERENCES goals(id),
    CONSTRAINT tasks_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id)
);
CREATE INDEX tasks_created ON tasks USING btree (created_at DESC);
CREATE INDEX tasks_search ON tasks USING gin (to_tsvector('russian'::regconfig, ((goal || ' '::text) || COALESCE(report, ''::text))));

CREATE TABLE agent_case_stages (
    case_id bigint NOT NULL,
    position integer NOT NULL,
    name text NOT NULL,
    status text NOT NULL,
    run_id bigint,
    result text,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    checks integer DEFAULT 0 NOT NULL,
    last_check text,
    next_check_at timestamp with time zone,
    deadline_at timestamp with time zone,
    overdue_told boolean DEFAULT false NOT NULL,
    round integer DEFAULT 1 NOT NULL,
    task_id bigint,
    CONSTRAINT agent_case_stages_pkey PRIMARY KEY (case_id, round, "position"),
    CONSTRAINT agent_case_stages_status_check CHECK ((status = ANY (ARRAY['running'::text, 'waiting'::text, 'done'::text, 'failed'::text, 'cancelled'::text]))),
    CONSTRAINT agent_case_stages_case_id_fkey FOREIGN KEY (case_id) REFERENCES agent_cases(id) ON DELETE CASCADE,
    CONSTRAINT agent_case_stages_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id),
    CONSTRAINT agent_case_stages_task_id_fkey FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE SET NULL
);

CREATE TABLE agent_hooks (
    id bigserial,
    agent_id bigint NOT NULL,
    name text NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    key_hash text NOT NULL,
    hint text NOT NULL,
    match text DEFAULT ''::text NOT NULL,
    telegram boolean DEFAULT false NOT NULL,
    last_at timestamp with time zone,
    last_status text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT agent_hooks_pkey PRIMARY KEY (id),
    CONSTRAINT agent_hooks_key_hash_key UNIQUE (key_hash),
    CONSTRAINT agent_hooks_name_check CHECK (((length(name) >= 1) AND (length(name) <= 80))),
    CONSTRAINT agent_hooks_agent_id_fkey FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
);
CREATE INDEX agent_hooks_agent ON agent_hooks USING btree (agent_id);

CREATE TABLE agent_links (
    id bigserial,
    from_agent_id bigint NOT NULL,
    to_agent_id bigint NOT NULL,
    rounds integer DEFAULT 5 NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT agent_links_pkey PRIMARY KEY (id),
    CONSTRAINT agent_links_from_agent_id_to_agent_id_key UNIQUE (from_agent_id, to_agent_id),
    CONSTRAINT agent_links_rounds_check CHECK (((rounds >= 0) AND (rounds <= 1000))),
    CONSTRAINT agent_links_from_agent_id_fkey FOREIGN KEY (from_agent_id) REFERENCES agents(id) ON DELETE CASCADE,
    CONSTRAINT agent_links_to_agent_id_fkey FOREIGN KEY (to_agent_id) REFERENCES agents(id) ON DELETE CASCADE
);

CREATE TABLE agent_proposals (
    id bigserial,
    run_id bigint,
    chat_project_id bigint,
    project_id bigint NOT NULL,
    draft jsonb NOT NULL,
    status text DEFAULT 'proposed'::text NOT NULL,
    agent_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    decided_at timestamp with time zone,
    base jsonb,
    CONSTRAINT agent_proposals_pkey PRIMARY KEY (id),
    CONSTRAINT agent_proposals_status_check CHECK ((status = ANY (ARRAY['proposed'::text, 'created'::text, 'applied'::text, 'rejected'::text]))),
    CONSTRAINT agent_proposals_agent_id_fkey FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE SET NULL,
    CONSTRAINT agent_proposals_chat_project_id_fkey FOREIGN KEY (chat_project_id) REFERENCES projects(id) ON DELETE CASCADE,
    CONSTRAINT agent_proposals_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    CONSTRAINT agent_proposals_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE SET NULL
);
CREATE INDEX agent_proposals_open ON agent_proposals USING btree (status, id);

CREATE TABLE nodes (
    id serial,
    name text NOT NULL,
    token_hash text NOT NULL,
    info jsonb DEFAULT '{}'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    last_seen_at timestamp with time zone,
    commands boolean DEFAULT false NOT NULL,
    command_mode text DEFAULT 'safe'::text NOT NULL,
    wild_until timestamp with time zone,
    CONSTRAINT nodes_pkey PRIMARY KEY (id),
    CONSTRAINT nodes_name_key UNIQUE (name),
    CONSTRAINT nodes_token_hash_key UNIQUE (token_hash),
    CONSTRAINT nodes_command_mode_check CHECK ((command_mode = ANY (ARRAY['safe'::text, 'normal'::text, 'wild'::text]))),
    CONSTRAINT nodes_name_check CHECK ((name ~ '^[a-z0-9][a-z0-9-]{0,30}$'::text))
);

CREATE TABLE node_tools (
    node_id integer NOT NULL,
    name text NOT NULL,
    description text DEFAULT ''::text NOT NULL,
    parameters jsonb NOT NULL,
    enabled boolean DEFAULT false NOT NULL,
    seen_at timestamp with time zone DEFAULT now() NOT NULL,
    acts boolean DEFAULT true NOT NULL,
    server text DEFAULT ''::text NOT NULL,
    CONSTRAINT node_tools_pkey PRIMARY KEY (node_id, name),
    CONSTRAINT node_tools_node_id_fkey FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE
);

CREATE TABLE agent_schedules (
    id bigserial,
    agent_id bigint NOT NULL,
    name text NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    every text NOT NULL,
    minutes integer,
    at time without time zone,
    weekday integer,
    monthday integer,
    tz text NOT NULL,
    action text NOT NULL,
    check_node_id integer,
    check_tool text,
    check_arguments jsonb DEFAULT '{}'::jsonb NOT NULL,
    catch_up boolean DEFAULT true NOT NULL,
    telegram boolean DEFAULT false NOT NULL,
    next_at timestamp with time zone NOT NULL,
    last_at timestamp with time zone,
    last_status text,
    last_result_hash text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT agent_schedules_pkey PRIMARY KEY (id),
    CONSTRAINT agent_schedules_action_check CHECK ((action = ANY (ARRAY['case'::text, 'check'::text]))),
    CONSTRAINT agent_schedules_every_check CHECK ((every = ANY (ARRAY['minutes'::text, 'day'::text, 'week'::text, 'month'::text]))),
    CONSTRAINT agent_schedules_minutes_check CHECK (((minutes >= 5) AND (minutes <= 10080))),
    CONSTRAINT agent_schedules_monthday_check CHECK ((((monthday >= 1) AND (monthday <= 28)) OR (monthday = '-1'::integer))),
    CONSTRAINT agent_schedules_name_check CHECK (((length(name) >= 1) AND (length(name) <= 80))),
    CONSTRAINT agent_schedules_weekday_check CHECK (((weekday >= 0) AND (weekday <= 6))),
    CONSTRAINT agent_schedules_agent_id_fkey FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE,
    CONSTRAINT agent_schedules_check_node_id_check_tool_fkey FOREIGN KEY (check_node_id, check_tool) REFERENCES node_tools(node_id, name) ON DELETE SET NULL
);
CREATE INDEX agent_schedules_due ON agent_schedules USING btree (next_at) WHERE enabled;

CREATE TABLE agent_stages (
    agent_id bigint NOT NULL,
    position integer NOT NULL,
    name text NOT NULL,
    instructions text DEFAULT ''::text NOT NULL,
    tools text[] DEFAULT '{}'::text[] NOT NULL,
    done_tool text,
    kind text DEFAULT 'work'::text NOT NULL,
    wait_tool text,
    wait_args jsonb DEFAULT '{}'::jsonb NOT NULL,
    wait_minutes integer,
    wait_hours integer,
    loop_to integer,
    loop_when text,
    loop_rounds integer,
    model text,
    CONSTRAINT agent_stages_pkey PRIMARY KEY (agent_id, "position"),
    CONSTRAINT agent_stages_kind_check CHECK ((kind = ANY (ARRAY['work'::text, 'wait'::text, 'task'::text]))),
    CONSTRAINT agent_stages_loop_rounds_check CHECK (((loop_rounds >= 2) AND (loop_rounds <= 20))),
    CONSTRAINT agent_stages_loop_to_check CHECK ((loop_to >= 1)),
    CONSTRAINT agent_stages_name_check CHECK (((length(name) >= 1) AND (length(name) <= 80))),
    CONSTRAINT agent_stages_position_check CHECK ((("position" >= 1) AND ("position" <= 20))),
    CONSTRAINT agent_stages_wait_hours_check CHECK (((wait_hours >= 1) AND (wait_hours <= 2160))),
    CONSTRAINT agent_stages_wait_minutes_check CHECK (((wait_minutes >= 1) AND (wait_minutes <= 1440))),
    CONSTRAINT agent_stages_agent_id_fkey FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
);

CREATE TABLE agent_tools (
    agent_id bigint NOT NULL,
    node_id integer NOT NULL,
    tool text NOT NULL,
    mode text NOT NULL,
    CONSTRAINT agent_tools_pkey PRIMARY KEY (agent_id, node_id, tool),
    CONSTRAINT agent_tools_mode_check CHECK ((mode = ANY (ARRAY['off'::text, 'on'::text, 'ask'::text]))),
    CONSTRAINT agent_tools_agent_id_fkey FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE,
    CONSTRAINT agent_tools_node_id_tool_fkey FOREIGN KEY (node_id, tool) REFERENCES node_tools(node_id, name) ON DELETE CASCADE
);

CREATE TABLE agent_versions (
    id bigserial,
    agent_id bigint NOT NULL,
    config jsonb NOT NULL,
    proposal_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT agent_versions_pkey PRIMARY KEY (id),
    CONSTRAINT agent_versions_agent_id_fkey FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE,
    CONSTRAINT agent_versions_proposal_id_fkey FOREIGN KEY (proposal_id) REFERENCES agent_proposals(id) ON DELETE SET NULL
);
CREATE INDEX agent_versions_agent ON agent_versions USING btree (agent_id, id DESC);

CREATE TABLE approvals (
    id bigserial,
    run_id bigint NOT NULL,
    agent_id bigint,
    node_id integer NOT NULL,
    tool text NOT NULL,
    arguments jsonb NOT NULL,
    status text NOT NULL,
    decided_by text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    decided_at timestamp with time zone,
    preview text,
    call text,
    step integer DEFAULT 0 NOT NULL,
    edited jsonb,
    note text,
    CONSTRAINT approvals_pkey PRIMARY KEY (id),
    CONSTRAINT approvals_decided_by_check CHECK ((decided_by = ANY (ARRAY['owner'::text, 'always'::text, 'timeout'::text, 'core'::text]))),
    CONSTRAINT approvals_status_check CHECK ((status = ANY (ARRAY['waiting'::text, 'approved'::text, 'denied'::text, 'expired'::text, 'cancelled'::text]))),
    CONSTRAINT approvals_agent_id_fkey FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE,
    CONSTRAINT approvals_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE INDEX approvals_waiting ON approvals USING btree (id) WHERE (status = 'waiting'::text);

CREATE TABLE chat_seen (
    conversation_id bigint NOT NULL,
    message_id bigint NOT NULL,
    CONSTRAINT chat_seen_pkey PRIMARY KEY (conversation_id),
    CONSTRAINT chat_seen_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE TABLE client_keys (
    id bigserial,
    name text NOT NULL,
    key_hash text NOT NULL,
    hint text NOT NULL,
    scopes text[] NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    last_used_at timestamp with time zone,
    CONSTRAINT client_keys_pkey PRIMARY KEY (id),
    CONSTRAINT client_keys_key_hash_key UNIQUE (key_hash),
    CONSTRAINT client_keys_name_key UNIQUE (name),
    CONSTRAINT client_keys_name_check CHECK ((name ~ '^[a-z0-9][a-z0-9-]{0,39}$'::text)),
    CONSTRAINT client_keys_scopes_check CHECK ((scopes <@ ARRAY['chat'::text, 'tasks'::text, 'goals'::text, 'memory'::text]))
);

CREATE TABLE client_memory (
    id bigserial,
    client_id bigint NOT NULL,
    key text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT client_memory_pkey PRIMARY KEY (id),
    CONSTRAINT client_memory_client_id_key_key UNIQUE (client_id, key),
    CONSTRAINT client_memory_client_id_fkey FOREIGN KEY (client_id) REFERENCES client_keys(id) ON DELETE CASCADE
);

CREATE TABLE command_auto (
    project_id bigint,
    until timestamp with time zone,
    CONSTRAINT command_auto_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);
CREATE UNIQUE INDEX command_auto_chat ON command_auto USING btree (COALESCE(project_id, (0)::bigint));

CREATE TABLE command_rules (
    id bigserial,
    node_id integer NOT NULL,
    root text NOT NULL,
    prefix text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    wild boolean DEFAULT false NOT NULL,
    agent_id bigint,
    network boolean DEFAULT false NOT NULL,
    CONSTRAINT command_rules_pkey PRIMARY KEY (id),
    CONSTRAINT command_rules_agent_id_fkey FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE,
    CONSTRAINT command_rules_node_id_fkey FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE
);
CREATE UNIQUE INDEX command_rules_agent ON command_rules USING btree (node_id, root, prefix, agent_id, network) WHERE (agent_id IS NOT NULL);
CREATE UNIQUE INDEX command_rules_owner ON command_rules USING btree (node_id, root, prefix, wild) WHERE (agent_id IS NULL);

CREATE TABLE extract_rows (
    id bigserial,
    task_id bigint NOT NULL,
    form_hash text NOT NULL,
    unit text NOT NULL,
    name text NOT NULL,
    text_hash text NOT NULL,
    item integer NOT NULL,
    data jsonb,
    quotes jsonb DEFAULT '{}'::jsonb NOT NULL,
    problem text,
    ok boolean NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    taken_from bigint,
    CONSTRAINT extract_rows_pkey PRIMARY KEY (id),
    CONSTRAINT extract_rows_task_id_form_hash_unit_item_key UNIQUE (task_id, form_hash, unit, item),
    CONSTRAINT extract_rows_task_id_fkey FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
);
CREATE INDEX extract_rows_reuse ON extract_rows USING btree (form_hash, name, text_hash);

CREATE TABLE hypotheses (
    id bigserial,
    goal_id bigint NOT NULL,
    source text NOT NULL,
    statement text NOT NULL,
    prediction text DEFAULT ''::text NOT NULL,
    status text NOT NULL,
    search_task_id bigint,
    judge_task_id bigint,
    test_number integer,
    verdict text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    decided_at timestamp with time zone,
    spec jsonb,
    result jsonb,
    alpha double precision,
    check_run_id bigint,
    check_key text,
    proposal text,
    proposal_at timestamp with time zone,
    watched_to date,
    misses integer DEFAULT 0 NOT NULL,
    CONSTRAINT hypotheses_pkey PRIMARY KEY (id),
    CONSTRAINT hypotheses_proposal_check CHECK ((proposal = ANY (ARRAY['open'::text, 'applied'::text, 'declined'::text]))),
    CONSTRAINT hypotheses_source_check CHECK ((source = ANY (ARRAY['owner'::text, 'generator'::text]))),
    CONSTRAINT hypotheses_status_check CHECK ((status = ANY (ARRAY['queued'::text, 'searching'::text, 'judging'::text, 'confirmed'::text, 'refuted'::text, 'untestable'::text, 'error'::text, 'dropped'::text, 'faded'::text]))),
    CONSTRAINT hypotheses_check_run_id_fkey FOREIGN KEY (check_run_id) REFERENCES runs(id) ON DELETE SET NULL,
    CONSTRAINT hypotheses_goal_id_fkey FOREIGN KEY (goal_id) REFERENCES goals(id) ON DELETE CASCADE,
    CONSTRAINT hypotheses_judge_task_id_fkey FOREIGN KEY (judge_task_id) REFERENCES tasks(id),
    CONSTRAINT hypotheses_search_task_id_fkey FOREIGN KEY (search_task_id) REFERENCES tasks(id)
);
CREATE INDEX hypotheses_goal ON hypotheses USING btree (goal_id, id);
CREATE UNIQUE INDEX hypotheses_one_check ON hypotheses USING btree (goal_id, check_key);

CREATE TABLE llm_nodes (
    id serial,
    name text NOT NULL,
    base_url text NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    num_ctx integer DEFAULT 16384 NOT NULL,
    max_parallel integer DEFAULT 1 NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    kind text DEFAULT 'ollama'::text NOT NULL,
    secret bytea,
    off_models text[] DEFAULT '{}'::text[] NOT NULL,
    prices jsonb DEFAULT '{}'::jsonb NOT NULL,
    CONSTRAINT llm_nodes_pkey PRIMARY KEY (id),
    CONSTRAINT llm_nodes_name_key UNIQUE (name),
    CONSTRAINT llm_nodes_kind_check CHECK ((kind = ANY (ARRAY['ollama'::text, 'openai'::text, 'anthropic'::text]))),
    CONSTRAINT llm_nodes_max_parallel_check CHECK (((max_parallel >= 1) AND (max_parallel <= 8))),
    CONSTRAINT llm_nodes_num_ctx_check CHECK (((num_ctx >= 2048) AND (num_ctx <= 262144)))
);

CREATE TABLE memory_checks (
    id bigserial,
    project_id bigint,
    question text NOT NULL,
    expect text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT memory_checks_pkey PRIMARY KEY (id),
    CONSTRAINT memory_checks_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE memory_items (
    id bigserial,
    project_id bigint,
    kind text NOT NULL,
    source text NOT NULL,
    source_id bigint NOT NULL,
    title text DEFAULT ''::text NOT NULL,
    body text NOT NULL,
    trust text NOT NULL,
    hash text NOT NULL,
    chunked_hash text,
    conversation_id bigint,
    happened_at timestamp with time zone DEFAULT now() NOT NULL,
    superseded_by bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    distilled_at timestamp with time zone,
    CONSTRAINT memory_items_pkey PRIMARY KEY (id),
    CONSTRAINT memory_items_source_source_id_key UNIQUE (source, source_id),
    CONSTRAINT memory_items_kind_check CHECK ((kind = ANY (ARRAY['fact'::text, 'document'::text, 'episode'::text]))),
    CONSTRAINT memory_items_trust_check CHECK ((trust = ANY (ARRAY['confirmed'::text, 'proposed'::text, 'auto'::text]))),
    CONSTRAINT memory_items_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES conversations(id),
    CONSTRAINT memory_items_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    CONSTRAINT memory_items_superseded_by_fkey FOREIGN KEY (superseded_by) REFERENCES memory_items(id) ON DELETE SET NULL
);
CREATE INDEX memory_items_project ON memory_items USING btree (project_id);

CREATE TABLE memory_chunks (
    id bigserial,
    item_id bigint NOT NULL,
    ord integer NOT NULL,
    heading text DEFAULT ''::text NOT NULL,
    text text NOT NULL,
    embedding vector,
    embed_model text,
    embedded_at timestamp with time zone,
    tsv tsvector GENERATED ALWAYS AS ((setweight(to_tsvector('russian'::regconfig, heading), 'A'::"char") || setweight(to_tsvector('russian'::regconfig, text), 'B'::"char"))) STORED,
    CONSTRAINT memory_chunks_pkey PRIMARY KEY (id),
    CONSTRAINT memory_chunks_item_id_ord_key UNIQUE (item_id, ord),
    CONSTRAINT memory_chunks_item_id_fkey FOREIGN KEY (item_id) REFERENCES memory_items(id) ON DELETE CASCADE
);
CREATE INDEX memory_chunks_model ON memory_chunks USING btree (embed_model);
CREATE INDEX memory_chunks_tsv ON memory_chunks USING gin (tsv);

CREATE TABLE memory_conflicts (
    id bigserial,
    fact_ids bigint[] NOT NULL,
    note text DEFAULT ''::text NOT NULL,
    status text DEFAULT 'open'::text NOT NULL,
    run_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    decided_at timestamp with time zone,
    CONSTRAINT memory_conflicts_pkey PRIMARY KEY (id),
    CONSTRAINT memory_conflicts_status_check CHECK ((status = ANY (ARRAY['open'::text, 'kept'::text, 'both'::text]))),
    CONSTRAINT memory_conflicts_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE SET NULL
);
CREATE INDEX memory_conflicts_open ON memory_conflicts USING btree (status);

CREATE TABLE memory_entities (
    id bigserial,
    project_id bigint,
    name text NOT NULL,
    label text DEFAULT ''::text NOT NULL,
    aliases text[] DEFAULT '{}'::text[] NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    tidied_at timestamp with time zone,
    owner boolean DEFAULT false NOT NULL,
    CONSTRAINT memory_entities_pkey PRIMARY KEY (id),
    CONSTRAINT memory_entities_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);
CREATE UNIQUE INDEX memory_entities_name ON memory_entities USING btree (COALESCE(project_id, (0)::bigint), lower(name));
CREATE UNIQUE INDEX memory_entities_owner ON memory_entities USING btree (owner) WHERE owner;

CREATE TABLE memory_facts (
    id bigserial,
    project_id bigint,
    text text NOT NULL,
    status text NOT NULL,
    replaces bigint,
    item_id bigint,
    origin text DEFAULT ''::text NOT NULL,
    run_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    decided_at timestamp with time zone,
    linked_at timestamp with time zone,
    remind_on date,
    holds_until date,
    reminded_at timestamp with time zone,
    merges bigint[] DEFAULT '{}'::bigint[] NOT NULL,
    tidied_at timestamp with time zone,
    remind_at timestamp with time zone,
    owner_link boolean DEFAULT false NOT NULL,
    CONSTRAINT memory_facts_pkey PRIMARY KEY (id),
    CONSTRAINT memory_facts_status_check CHECK ((status = ANY (ARRAY['proposed'::text, 'confirmed'::text, 'rejected'::text, 'replaced'::text]))),
    CONSTRAINT memory_facts_item_id_fkey FOREIGN KEY (item_id) REFERENCES memory_items(id) ON DELETE SET NULL,
    CONSTRAINT memory_facts_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    CONSTRAINT memory_facts_replaces_fkey FOREIGN KEY (replaces) REFERENCES memory_facts(id) ON DELETE SET NULL,
    CONSTRAINT memory_facts_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE SET NULL
);
CREATE INDEX memory_facts_remind ON memory_facts USING btree (remind_at) WHERE ((reminded_at IS NULL) AND (remind_at IS NOT NULL));
CREATE INDEX memory_facts_status ON memory_facts USING btree (status, project_id);

CREATE TABLE node_folders (
    id bigserial,
    node_id integer NOT NULL,
    path text NOT NULL,
    status text NOT NULL,
    why text DEFAULT ''::text NOT NULL,
    run_id bigint,
    project_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    decided_at timestamp with time zone,
    write boolean DEFAULT false NOT NULL,
    memory boolean DEFAULT false NOT NULL,
    memory_project bigint,
    memory_scanned_at timestamp with time zone,
    memory_error text,
    CONSTRAINT node_folders_pkey PRIMARY KEY (id),
    CONSTRAINT node_folders_status_check CHECK ((status = ANY (ARRAY['asked'::text, 'granted'::text, 'denied'::text, 'revoked'::text]))),
    CONSTRAINT node_folders_memory_project_fkey FOREIGN KEY (memory_project) REFERENCES projects(id) ON DELETE SET NULL,
    CONSTRAINT node_folders_node_id_fkey FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE,
    CONSTRAINT node_folders_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE SET NULL,
    CONSTRAINT node_folders_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE SET NULL
);
CREATE UNIQUE INDEX node_folders_open ON node_folders USING btree (node_id, path, write) WHERE (status = ANY (ARRAY['asked'::text, 'granted'::text]));

CREATE TABLE memory_files (
    id bigserial,
    folder_id bigint,
    path text NOT NULL,
    stamp text NOT NULL,
    read_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT memory_files_pkey PRIMARY KEY (id),
    CONSTRAINT memory_files_folder_id_path_key UNIQUE NULLS NOT DISTINCT (folder_id, path),
    CONSTRAINT memory_files_folder_id_fkey FOREIGN KEY (folder_id) REFERENCES node_folders(id) ON DELETE CASCADE
);

CREATE TABLE memory_links (
    id bigserial,
    fact_id bigint NOT NULL,
    subject_id bigint NOT NULL,
    relation text NOT NULL,
    object_id bigint NOT NULL,
    CONSTRAINT memory_links_pkey PRIMARY KEY (id),
    CONSTRAINT memory_links_fact_id_fkey FOREIGN KEY (fact_id) REFERENCES memory_facts(id) ON DELETE CASCADE,
    CONSTRAINT memory_links_object_id_fkey FOREIGN KEY (object_id) REFERENCES memory_entities(id) ON DELETE CASCADE,
    CONSTRAINT memory_links_subject_id_fkey FOREIGN KEY (subject_id) REFERENCES memory_entities(id) ON DELETE CASCADE
);
CREATE INDEX memory_links_fact ON memory_links USING btree (fact_id);
CREATE INDEX memory_links_object ON memory_links USING btree (object_id);
CREATE INDEX memory_links_subject ON memory_links USING btree (subject_id);

CREATE TABLE memory_mentions (
    fact_id bigint NOT NULL,
    entity_id bigint NOT NULL,
    CONSTRAINT memory_mentions_pkey PRIMARY KEY (fact_id, entity_id),
    CONSTRAINT memory_mentions_entity_id_fkey FOREIGN KEY (entity_id) REFERENCES memory_entities(id) ON DELETE CASCADE,
    CONSTRAINT memory_mentions_fact_id_fkey FOREIGN KEY (fact_id) REFERENCES memory_facts(id) ON DELETE CASCADE
);
CREATE INDEX memory_mentions_entity ON memory_mentions USING btree (entity_id);

CREATE TABLE memory_thing_merges (
    id bigserial,
    into_id bigint NOT NULL,
    project_id bigint,
    name text NOT NULL,
    label text DEFAULT ''::text NOT NULL,
    aliases text[] DEFAULT '{}'::text[] NOT NULL,
    into_aliases text[] DEFAULT '{}'::text[] NOT NULL,
    fact_ids bigint[] DEFAULT '{}'::bigint[] NOT NULL,
    shared bigint[] DEFAULT '{}'::bigint[] NOT NULL,
    subject_links bigint[] DEFAULT '{}'::bigint[] NOT NULL,
    object_links bigint[] DEFAULT '{}'::bigint[] NOT NULL,
    dropped jsonb DEFAULT '[]'::jsonb NOT NULL,
    run_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    undone_at timestamp with time zone,
    restored_id bigint,
    CONSTRAINT memory_thing_merges_pkey PRIMARY KEY (id),
    CONSTRAINT memory_thing_merges_into_id_fkey FOREIGN KEY (into_id) REFERENCES memory_entities(id) ON DELETE CASCADE,
    CONSTRAINT memory_thing_merges_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    CONSTRAINT memory_thing_merges_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE SET NULL
);
CREATE INDEX memory_thing_merges_into ON memory_thing_merges USING btree (into_id);

CREATE TABLE messages (
    id bigserial,
    conversation_id bigint NOT NULL,
    role text NOT NULL,
    content text NOT NULL,
    channel text NOT NULL,
    run_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    task_id bigint,
    files jsonb,
    retried_at timestamp with time zone,
    CONSTRAINT messages_pkey PRIMARY KEY (id),
    CONSTRAINT messages_role_check CHECK ((role = ANY (ARRAY['user'::text, 'assistant'::text]))),
    CONSTRAINT messages_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES conversations(id),
    CONSTRAINT messages_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id),
    CONSTRAINT messages_task_id_fkey FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
);
CREATE INDEX messages_conversation ON messages USING btree (conversation_id, id);

CREATE TABLE node_commands (
    id bigserial,
    node_id integer NOT NULL,
    root text NOT NULL,
    cwd text NOT NULL,
    command text NOT NULL,
    why text DEFAULT ''::text NOT NULL,
    write boolean NOT NULL,
    network boolean DEFAULT false NOT NULL,
    status text NOT NULL,
    decided_by text,
    note text,
    run_id bigint,
    project_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    decided_at timestamp with time zone,
    mode text DEFAULT 'safe'::text NOT NULL,
    CONSTRAINT node_commands_pkey PRIMARY KEY (id),
    CONSTRAINT node_commands_status_check CHECK ((status = ANY (ARRAY['asked'::text, 'approved'::text, 'denied'::text, 'expired'::text]))),
    CONSTRAINT node_commands_node_id_fkey FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE,
    CONSTRAINT node_commands_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE SET NULL,
    CONSTRAINT node_commands_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE SET NULL
);
CREATE INDEX node_commands_asked ON node_commands USING btree (status) WHERE (status = 'asked'::text);

CREATE TABLE node_join_codes (
    code_hash text NOT NULL,
    name text NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    used_at timestamp with time zone,
    CONSTRAINT node_join_codes_pkey PRIMARY KEY (code_hash)
);

CREATE TABLE note_proposals (
    id bigserial,
    run_id bigint,
    text text NOT NULL,
    status text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    decided_at timestamp with time zone,
    project_id bigint,
    CONSTRAINT note_proposals_pkey PRIMARY KEY (id),
    CONSTRAINT note_proposals_status_check CHECK ((status = ANY (ARRAY['proposed'::text, 'accepted'::text, 'rejected'::text]))),
    CONSTRAINT note_proposals_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id),
    CONSTRAINT note_proposals_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE owner (
    id integer NOT NULL,
    password_hash text NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT owner_pkey PRIMARY KEY (id),
    CONSTRAINT owner_id_check CHECK ((id = 1))
);

CREATE TABLE plugins (
    id bigserial,
    name text NOT NULL,
    base_url text,
    manifest jsonb NOT NULL,
    script text,
    script_sha256 text,
    client_key_id bigint,
    enabled boolean DEFAULT true NOT NULL,
    pending_manifest jsonb,
    pending_script text,
    pending_sha256 text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    approved_at timestamp with time zone DEFAULT now() NOT NULL,
    settings jsonb DEFAULT '{}'::jsonb NOT NULL,
    source text,
    checked_at timestamp with time zone,
    check_error text,
    update_seen text,
    source_commit text,
    pending_commit text,
    install_node text,
    CONSTRAINT plugins_pkey PRIMARY KEY (id),
    CONSTRAINT plugins_name_key UNIQUE (name),
    CONSTRAINT plugins_name_check CHECK ((name ~ '^[a-z0-9][a-z0-9-]{0,39}$'::text)),
    CONSTRAINT plugins_client_key_id_fkey FOREIGN KEY (client_key_id) REFERENCES client_keys(id) ON DELETE SET NULL
);

CREATE TABLE skills (
    id bigserial,
    name text NOT NULL,
    axis text NOT NULL,
    parent_id bigint,
    role text,
    source_kind text,
    project_id bigint,
    enabled boolean DEFAULT true NOT NULL,
    version integer DEFAULT 1 NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    task_kind text,
    seen_at timestamp with time zone,
    CONSTRAINT skills_pkey PRIMARY KEY (id),
    CONSTRAINT skills_name_key UNIQUE (name),
    CONSTRAINT skills_axis_check CHECK ((axis = ANY (ARRAY['domain'::text, 'role'::text, 'tool'::text]))),
    CONSTRAINT skills_check CHECK (((axis = 'domain'::text) OR (parent_id IS NULL))),
    CONSTRAINT skills_check1 CHECK (((axis = 'role'::text) = (role IS NOT NULL))),
    CONSTRAINT skills_check2 CHECK (((axis = 'tool'::text) = (source_kind IS NOT NULL))),
    CONSTRAINT skills_name_check CHECK ((name ~ '^[a-z0-9][a-z0-9-]{0,47}$'::text)),
    CONSTRAINT skills_role_check CHECK ((role = ANY (ARRAY['plan'::text, 'check'::text, 'helper'::text, 'review'::text, 'report'::text]))),
    CONSTRAINT skills_source_kind_check CHECK ((source_kind = ANY (ARRAY['clickhouse'::text, 'postgres'::text, 'mssql'::text, 'files'::text]))),
    CONSTRAINT skills_task_kind_check CHECK ((task_kind = ANY (ARRAY['analysis'::text, 'general'::text]))),
    CONSTRAINT skills_task_kind_of_roles CHECK (((axis = 'role'::text) OR (task_kind IS NULL))),
    CONSTRAINT skills_parent_id_fkey FOREIGN KEY (parent_id) REFERENCES skills(id),
    CONSTRAINT skills_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);
CREATE INDEX skills_parent ON skills USING btree (parent_id);

CREATE TABLE project_skills (
    project_id bigint NOT NULL,
    skill_id bigint NOT NULL,
    position integer NOT NULL,
    CONSTRAINT project_skills_pkey PRIMARY KEY (project_id, skill_id),
    CONSTRAINT project_skills_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    CONSTRAINT project_skills_skill_id_fkey FOREIGN KEY (skill_id) REFERENCES skills(id) ON DELETE CASCADE
);

CREATE TABLE sources (
    id serial,
    name text NOT NULL,
    kind text NOT NULL,
    description text DEFAULT ''::text NOT NULL,
    node_id integer,
    url text NOT NULL,
    username text NOT NULL,
    secret bytea,
    settings jsonb DEFAULT '{}'::jsonb NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT sources_pkey PRIMARY KEY (id),
    CONSTRAINT sources_name_key UNIQUE (name),
    CONSTRAINT sources_kind_check CHECK ((kind = ANY (ARRAY['clickhouse'::text, 'postgres'::text, 'mssql'::text, 'files'::text]))),
    CONSTRAINT sources_name_check CHECK ((name ~ '^[a-z][a-z0-9_]{0,29}$'::text)),
    CONSTRAINT sources_node_id_fkey FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE SET NULL
);

CREATE TABLE project_sources (
    project_id bigint NOT NULL,
    source_id integer NOT NULL,
    CONSTRAINT project_sources_pkey PRIMARY KEY (project_id, source_id),
    CONSTRAINT project_sources_project_id_fkey FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    CONSTRAINT project_sources_source_id_fkey FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
);
CREATE INDEX project_sources_source ON project_sources USING btree (source_id);

CREATE TABLE queries (
    id bigserial,
    run_id bigint,
    step integer,
    node text NOT NULL,
    tool text NOT NULL,
    arguments jsonb NOT NULL,
    sql text NOT NULL,
    columns jsonb NOT NULL,
    rows jsonb NOT NULL,
    row_count bigint NOT NULL,
    result_sha256 text NOT NULL,
    stats jsonb DEFAULT '{}'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    source text,
    CONSTRAINT queries_pkey PRIMARY KEY (id),
    CONSTRAINT queries_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE SET NULL
);
CREATE INDEX queries_run ON queries USING btree (run_id);

CREATE TABLE query_checks (
    id bigserial,
    query_id bigint NOT NULL,
    result_sha256 text,
    row_count bigint,
    matched boolean,
    error text,
    checked_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT query_checks_pkey PRIMARY KEY (id),
    CONSTRAINT query_checks_query_id_fkey FOREIGN KEY (query_id) REFERENCES queries(id) ON DELETE CASCADE
);
CREATE INDEX query_checks_query ON query_checks USING btree (query_id);

CREATE TABLE query_templates (
    id bigserial,
    source_id bigint NOT NULL,
    name text NOT NULL,
    description text DEFAULT ''::text NOT NULL,
    sql text NOT NULL,
    params jsonb DEFAULT '[]'::jsonb NOT NULL,
    checked_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT query_templates_pkey PRIMARY KEY (id),
    CONSTRAINT query_templates_source_id_name_key UNIQUE (source_id, name),
    CONSTRAINT query_templates_name_check CHECK ((name ~ '^[a-z][a-z0-9_]{0,62}$'::text)),
    CONSTRAINT query_templates_source_id_fkey FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
);

CREATE TABLE questions (
    id bigserial,
    run_id bigint NOT NULL,
    question text NOT NULL,
    answer text,
    status text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    answered_at timestamp with time zone,
    options text[] DEFAULT '{}'::text[] NOT NULL,
    CONSTRAINT questions_pkey PRIMARY KEY (id),
    CONSTRAINT questions_status_check CHECK ((status = ANY (ARRAY['open'::text, 'answered'::text, 'cancelled'::text]))),
    CONSTRAINT questions_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE INDEX questions_open ON questions USING btree (id) WHERE (status = 'open'::text);

CREATE TABLE ratings (
    id bigserial,
    message_id bigint,
    task_id bigint,
    run_id bigint,
    good boolean NOT NULL,
    note text DEFAULT ''::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ratings_pkey PRIMARY KEY (id),
    CONSTRAINT ratings_check CHECK (((message_id IS NULL) <> (task_id IS NULL))),
    CONSTRAINT ratings_message_id_fkey FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE,
    CONSTRAINT ratings_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE SET NULL,
    CONSTRAINT ratings_task_id_fkey FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
);
CREATE UNIQUE INDEX ratings_message ON ratings USING btree (message_id) WHERE (message_id IS NOT NULL);
CREATE UNIQUE INDEX ratings_task ON ratings USING btree (task_id) WHERE (task_id IS NOT NULL);

CREATE TABLE sessions (
    token_hash text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    CONSTRAINT sessions_pkey PRIMARY KEY (token_hash)
);

CREATE TABLE settings (
    key text NOT NULL,
    value jsonb NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT settings_pkey PRIMARY KEY (key)
);

CREATE TABLE skill_fixes (
    id bigserial,
    task_id bigint NOT NULL,
    run_id bigint,
    status text DEFAULT 'working'::text NOT NULL,
    skill_id bigint,
    base_version integer,
    summary text,
    body text,
    why text DEFAULT ''::text NOT NULL,
    version integer,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    decided_at timestamp with time zone,
    CONSTRAINT skill_fixes_pkey PRIMARY KEY (id),
    CONSTRAINT skill_fixes_status_check CHECK ((status = ANY (ARRAY['working'::text, 'waiting'::text, 'none'::text, 'failed'::text, 'accepted'::text, 'rejected'::text]))),
    CONSTRAINT skill_fixes_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE SET NULL,
    CONSTRAINT skill_fixes_skill_id_fkey FOREIGN KEY (skill_id) REFERENCES skills(id) ON DELETE CASCADE,
    CONSTRAINT skill_fixes_task_id_fkey FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
);
CREATE INDEX skill_fixes_task ON skill_fixes USING btree (task_id);

CREATE TABLE skill_versions (
    skill_id bigint NOT NULL,
    version integer NOT NULL,
    summary text NOT NULL,
    body text NOT NULL,
    reference text DEFAULT ''::text NOT NULL,
    note text DEFAULT ''::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT skill_versions_pkey PRIMARY KEY (skill_id, version),
    CONSTRAINT skill_versions_body_check CHECK (((length(body) >= 1) AND (length(body) <= 4000))),
    CONSTRAINT skill_versions_reference_check CHECK ((length(reference) <= 20000)),
    CONSTRAINT skill_versions_summary_check CHECK (((length(summary) >= 1) AND (length(summary) <= 300))),
    CONSTRAINT skill_versions_skill_id_fkey FOREIGN KEY (skill_id) REFERENCES skills(id) ON DELETE CASCADE
);

CREATE TABLE source_lessons (
    id bigserial,
    source_id bigint NOT NULL,
    key text NOT NULL,
    name text DEFAULT ''::text NOT NULL,
    rule text,
    status text DEFAULT 'watching'::text NOT NULL,
    why text DEFAULT ''::text NOT NULL,
    edited boolean DEFAULT false NOT NULL,
    tried_at integer DEFAULT 0 NOT NULL,
    run_id bigint,
    active_since timestamp with time zone,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT source_lessons_pkey PRIMARY KEY (id),
    CONSTRAINT source_lessons_source_id_key_key UNIQUE (source_id, key),
    CONSTRAINT source_lessons_status_check CHECK ((status = ANY (ARRAY['watching'::text, 'active'::text, 'off'::text, 'removed'::text]))),
    CONSTRAINT source_lessons_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE SET NULL,
    CONSTRAINT source_lessons_source_id_fkey FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
);

CREATE TABLE source_lesson_tasks (
    lesson_id bigint NOT NULL,
    task_id bigint NOT NULL,
    kind text NOT NULL,
    example jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT source_lesson_tasks_pkey PRIMARY KEY (lesson_id, task_id),
    CONSTRAINT source_lesson_tasks_kind_check CHECK ((kind = ANY (ARRAY['pair'::text, 'miss'::text, 'clean'::text]))),
    CONSTRAINT source_lesson_tasks_lesson_id_fkey FOREIGN KEY (lesson_id) REFERENCES source_lessons(id) ON DELETE CASCADE,
    CONSTRAINT source_lesson_tasks_task_id_fkey FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
);
CREATE INDEX source_lesson_tasks_task ON source_lesson_tasks USING btree (task_id);

CREATE TABLE source_profiles (
    source text NOT NULL,
    table_name text NOT NULL,
    profile jsonb NOT NULL,
    queries bigint[] DEFAULT '{}'::bigint[] NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT source_profiles_pkey PRIMARY KEY (source, table_name)
);

CREATE TABLE task_steps (
    id bigserial,
    task_id bigint NOT NULL,
    position integer NOT NULL,
    kind text NOT NULL,
    title text NOT NULL,
    instructions text DEFAULT ''::text NOT NULL,
    status text NOT NULL,
    run_id bigint,
    result text,
    skills jsonb,
    material jsonb,
    CONSTRAINT task_steps_pkey PRIMARY KEY (id),
    CONSTRAINT task_steps_task_id_position_key UNIQUE (task_id, "position"),
    CONSTRAINT task_steps_kind_check CHECK ((kind = ANY (ARRAY['plan'::text, 'check'::text, 'combine'::text, 'review'::text, 'report'::text]))),
    CONSTRAINT task_steps_status_check CHECK ((status = ANY (ARRAY['pending'::text, 'running'::text, 'done'::text, 'failed'::text, 'cancelled'::text]))),
    CONSTRAINT task_steps_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id),
    CONSTRAINT task_steps_task_id_fkey FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
);

CREATE TABLE topic_breaks (
    id bigserial,
    conversation_id bigint NOT NULL,
    after_message bigint NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT topic_breaks_pkey PRIMARY KEY (id),
    CONSTRAINT topic_breaks_conversation_id_fkey FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE INDEX topic_breaks_conversation ON topic_breaks USING btree (conversation_id, after_message);

CREATE TABLE trace_spans (
    id bigserial,
    run_id bigint NOT NULL,
    step integer NOT NULL,
    kind text NOT NULL,
    name text NOT NULL,
    input jsonb NOT NULL,
    output jsonb,
    error text,
    node text,
    model text,
    tokens_in integer,
    tokens_out integer,
    started_at timestamp with time zone NOT NULL,
    duration_ms integer NOT NULL,
    gen_ms integer,
    cost numeric(14,6),
    CONSTRAINT trace_spans_pkey PRIMARY KEY (id),
    CONSTRAINT trace_spans_kind_check CHECK ((kind = ANY (ARRAY['llm'::text, 'tool'::text]))),
    CONSTRAINT trace_spans_run_id_fkey FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE INDEX trace_spans_cost ON trace_spans USING btree (started_at) WHERE (cost IS NOT NULL);
CREATE INDEX trace_spans_llm_started ON trace_spans USING btree (started_at) WHERE (kind = 'llm'::text);
CREATE INDEX trace_spans_run ON trace_spans USING btree (run_id, id);

ALTER TABLE goals ADD CONSTRAINT goals_passport_task_id_fkey FOREIGN KEY (passport_task_id) REFERENCES tasks(id);
-- ---- The first chats -------------------------------------------------------
-- The main chat, and the one the background memory runs are traced under.

INSERT INTO conversations (title) VALUES ('Prophet');
WITH c AS (INSERT INTO conversations (title) VALUES ('Memory index') RETURNING id)
INSERT INTO settings (key, value) SELECT 'memory_conversation', to_jsonb(id) FROM c;

-- ---- The first skills --------------------------------------------------------
-- General method only; the owner adds skills of a field (prophet/skills.py).

-- analyst
WITH s AS (
    INSERT INTO skills (name, axis, role, source_kind, task_kind, seen_at)
    VALUES ('analyst', 'domain', NULL, NULL, NULL, now()) RETURNING id
)
INSERT INTO skill_versions (skill_id, version, summary, body, reference) SELECT id, 1,
'Data analysis in general: hypotheses, controls, noise, honest coverage.',
'- Turn the question into hypotheses that a number can confirm or refute, and fix the threshold before you look at the result.
- Define the event once and use that exact definition everywhere; relative to the object''s own usual level, computed only from days before the event.
- Every effect needs a control: the same object at other times, or other objects at the same time and in the same segment. Without a control it is not a finding.
- Measure the noise: how often the same "effect" shows up in the other direction (the mirror) or on random days. A result no stronger than its mirror is noise.
- A threshold must be reachable: if the noise is wider than the effect you could ever see, say the test cannot decide, do not report "not found".
- Cover the whole period the goal names. If a query is too heavy, split the period into chunks and add them up; never shrink the period or take a top-N silently.
- State the dates each number covers. "Whole period" only when the queries cover it.
- Small samples, a few objects, regression to the mean, a leak of the future and mixed denominators break conclusions: check for them.
- Every number comes from a query result or compute, with its query number. A value no query computed is not stated.
- "Not testable with this data" is a valid answer and better than a guess.',
''
FROM s;

-- clickhouse-sql
WITH s AS (
    INSERT INTO skills (name, axis, role, source_kind, task_kind, seen_at)
    VALUES ('clickhouse-sql', 'tool', NULL, 'clickhouse', NULL, now()) RETURNING id
)
INSERT INTO skill_versions (skill_id, version, summary, body, reference) SELECT id, 1,
'Writing ClickHouse SQL that runs the first time.',
'- One statement per call; independent queries go in one answer as several calls and run at the same time.
- Always filter the date first (WHERE on the date or time column), then aggregate in the query (GROUP BY, countIf, sumIf, avgIf, uniqExact); never pull raw rows to count by hand.
- No correlated subqueries: use a JOIN on the full key (for example id and day), window functions, or argMax/argMin.
- Conditional counts: countIf(cond), sumIf(x, cond), avgIf(x, cond); shares: countIf(cond) / count().
- Dates: toDate(t), toStartOfHour(t), toHour(t), toTimeZone(t, ''America/New_York''); literals toDate(''2026-10-01''), toDateTime(''2026-10-01 00:00:00'').
- Percentiles: quantile(0.9)(x), quantiles(0.5, 0.9)(x); median(x).
- An alias defined in SELECT can be used in WHERE and GROUP BY of the same query, but not in another query.
- A heavy query (many days, a self-join of pairs) runs per chunk of days: run the chunks as separate calls in one answer and add the results up.
- On an error read the code: 46 unknown function, 47 unknown identifier (a column or alias), 62 syntax, 43 and 386 types (cast with toInt64, toFloat64, toString). Fix the query; an error is never "no access".
- Open read_skill("clickhouse-sql") for the longer reference.',
'ClickHouse reference for analysts

Names that differ from other SQL:
- count(DISTINCT x) works; uniqExact(x) is the same; uniq(x) is approximate.
- string_agg -> arrayStringConcat(groupArray(x), '',''); array_agg -> groupArray(x).
- percentile_cont(0.9) WITHIN GROUP -> quantile(0.9)(x); exact: quantileExact(0.9)(x).
- date_trunc(''hour'', t) -> toStartOfHour(t); date_trunc(''day'', t) -> toDate(t) or toStartOfDay(t).
- extract(hour from t) -> toHour(t); extract(dow from t) -> toDayOfWeek(t) (Monday = 1).
- t::date -> toDate(t); cast(x as Float64) or toFloat64(x).
- coalesce works; ifNull(x, 0); nullIf(x, 0).
- CASE WHEN works; multiIf(c1, v1, c2, v2, v_else) is shorter.
- ILIKE works; match(s, ''regexp''); position(s, ''sub'').
- Days between: dateDiff(''day'', a, b); filter out NULL and empty dates first.

Window functions:
- avg(x) OVER (PARTITION BY id ORDER BY d ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING)
  is the average of the 7 earlier rows: a baseline that does not leak the day itself.
- lagInFrame(x) OVER (PARTITION BY id ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING);
  the ORDER BY column must be selected.
- row_number() OVER (PARTITION BY id ORDER BY d).

The first and last of a group without a subquery:
- argMax(value, time) is the value at the latest time; argMin at the earliest.
- min(t), max(t) per group; then JOIN on the group key.

Joins:
- JOIN on every key column (id AND day), or rows multiply.
- Put the smaller table on the right side of the JOIN.
- A self-join of pairs over many days is heavy: run it per chunk of 2-3 days.

Limits:
- LIMIT n BY key keeps n rows per key (for example the top 5 per day); never use it to sample a period you claim to cover.
- WITH x AS (SELECT ...) SELECT ... FROM x: a named subquery; it is run where it is used.
- Large IN lists: use a JOIN on a subquery instead.

Common errors:
- 46 UNKNOWN_FUNCTION: the name is from another dialect; see above.
- 47 UNKNOWN_IDENTIFIER: a column or alias that does not exist at that point; check DESCRIBE TABLE and where the alias is defined.
- 1 / correlated subquery is not supported: rewrite as a JOIN or a window function.
- 386 NO_COMMON_TYPE and 43 ILLEGAL_TYPE_OF_ARGUMENT: cast both sides to one type.
- 62 SYNTAX_ERROR: read the position in the message.
- 159 or 241 (time or memory limit): split the period into chunks.'
FROM s;

-- planner-analyst
WITH s AS (
    INSERT INTO skills (name, axis, role, source_kind, task_kind, seen_at)
    VALUES ('planner-analyst', 'role', 'plan', NULL, 'analysis', now()) RETURNING id
)
INSERT INTO skill_versions (skill_id, version, summary, body, reference) SELECT id, 1,
'Planning a task so that it covers the whole question and runs side by side.',
'- When the goal names a period, the plan covers all of it. Work that is heavy over the whole period is split into chunks (for example 2-3 days), one step per chunk, side by side after the foundation, and one step adds them up.
- When the goal separates finding from confirming (two periods, two pools), confirmation is its own step with its own instructions; it is never optional.
- Write the metric, the thresholds and the period into every step that uses them, word for word the same.
- A step must say which dates it covers.',
''
FROM s;

-- checker-analyst
WITH s AS (
    INSERT INTO skills (name, axis, role, source_kind, task_kind, seen_at)
    VALUES ('checker-analyst', 'role', 'check', NULL, 'analysis', now()) RETURNING id
)
INSERT INTO skill_versions (skill_id, version, summary, body, reference) SELECT id, 1,
'Doing one step of a task without cutting corners.',
'- Cover the dates your step names. If a query is too heavy, split it by days and run the chunks in one answer; never narrow the period without saying so.
- Begin the result with the dates covered and the definitions used (the step''s, word for word).
- If a threshold turns out unreachable or a sample too small, say "cannot decide" and why, with numbers.',
''
FROM s;

-- reviewer-analyst
WITH s AS (
    INSERT INTO skills (name, axis, role, source_kind, task_kind, seen_at)
    VALUES ('reviewer-analyst', 'role', 'review', NULL, 'analysis', now()) RETURNING id
)
INSERT INTO skill_versions (skill_id, version, summary, body, reference) SELECT id, 1,
'Reviewing a task: coverage, cited numbers, consistent metrics, reachable thresholds.',
'Check these first, each with the queries (get_query):
- Coverage: do the dates in the cited queries cover the period each step claims? A step that claims a period its queries do not cover is wrong: name the dates really covered.
- Citations: is each key number in the result of the query it cites (that column, that value)? A number no query holds is struck.
- One metric: do all steps compute the metric with the same expression (same codes, same base, per row or per group)? Name any step that differs.
- Thresholds: is each threshold reachable given the measured noise? An unreachable threshold makes "not found" meaningless.
- Mandatory steps: was the confirmation (or any step the goal requires) actually done with its own query? If not, the conclusion is limited and says so.',
''
FROM s;

-- report-writer-analyst
WITH s AS (
    INSERT INTO skills (name, axis, role, source_kind, task_kind, seen_at)
    VALUES ('report-writer-analyst', 'role', 'report', NULL, 'analysis', now()) RETURNING id
)
INSERT INTO skill_versions (skill_id, version, summary, body, reference) SELECT id, 1,
'Writing the report: honest about coverage and limits.',
'- Say which dates the conclusions cover; "the whole period" only if the reviewer did not find gaps.
- Lead with the answer and how sure it is: confirmed, refuted, or cannot decide with this data, and why.
- Keep the reviewer''s corrections; never repeat a number the reviewer struck.',
''
FROM s;
