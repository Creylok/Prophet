-- Task kind Development: a script or a change to code in one folder, built
-- step by step and accepted by commands (`prophet/develop.py`).
ALTER TABLE tasks DROP CONSTRAINT tasks_kind_check;
ALTER TABLE tasks ADD CONSTRAINT tasks_kind_check
    CHECK (kind = ANY (ARRAY['analysis', 'general', 'swarm', 'development']));
