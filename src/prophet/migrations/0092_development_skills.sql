-- Role skills for Development tasks (the standard skills developer and debugger).
ALTER TABLE skills DROP CONSTRAINT skills_task_kind_check;
ALTER TABLE skills ADD CONSTRAINT skills_task_kind_check
    CHECK (task_kind = ANY (ARRAY['analysis', 'general', 'development']));
