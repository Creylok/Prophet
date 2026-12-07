"""Skills: method an agent follows, written and versioned by the owner.

A step of a task gets three kinds of skill:

- domain: a tree from general to specific (analyst > retail-analyst >
  shop-sales > store-12-analyst). A step gets up to BRANCHES_MAX branches:
  the skills the planner chose for it, else the project's own; a skill
  brings its parents along, so a child only adds to them, and a parent two
  branches share is given once;
- role: how to do one kind of step (plan, check, helper, review, report);
  every enabled role skill of that kind and of the task's kind (Analysis
  or General; none = both) is given;
- tool: how to use a kind of source, given when the step's project may
  query a source of that kind.

Skills are text in the prompt: they change what the model is told, never
what it may do. Tools, permissions and the order of the work stay in code.
A skill holds method; facts about the data stay in project memory. Long
help (`reference`) is not in the prompt: an agent opens it with read_skill.
"""

from pathlib import Path

from prophet.tools import Tool, ToolError

AXES = ("domain", "role", "tool")
TASK_KINDS = ("analysis", "general", "development")
ROLES = ("plan", "check", "helper", "review", "report")
MAX_DEPTH = 4  # levels of the domain tree a step gets
BRANCHES_MAX = 2  # domain branches a step gets (and a project's own skills): each costs prompt
SUMMARY_LIMIT = 300
BODY_LIMIT = 4000
REFERENCE_LIMIT = 20000

_ACTIVE = (
    "SELECT s.id, s.name, s.axis, s.parent_id, s.role, s.source_kind, s.project_id,"
    " s.task_kind, s.enabled, s.version, v.summary, v.body,"
    " length(v.reference) > 0 AS has_reference"
    " FROM skills s JOIN skill_versions v ON v.skill_id = s.id AND v.version = s.version"
)


def visible(skill: dict, project_id: int | None) -> bool:
    """May a run in this project use this skill? A project's own skill stays in it."""
    return skill["project_id"] is None or skill["project_id"] == project_id


async def catalog(conn, project_id: int | None) -> list[dict]:
    """The domain skills a planner may give a step: name, one line, parent."""
    rows = await (
        await conn.execute(
            _ACTIVE + " WHERE s.axis = 'domain' AND s.enabled"
            " AND (s.project_id IS NULL OR s.project_id = %s) ORDER BY s.name",
            (project_id,),
        )
    ).fetchall()
    names = {r["id"]: r["name"] for r in rows}
    return [
        {"name": r["name"], "summary": r["summary"], "parent": names.get(r["parent_id"])}
        for r in rows
    ]


async def project_skills(conn, project_id: int | None) -> list[str]:
    """The domain skills a project's steps get when the plan names none, in order."""
    if project_id is None:
        return []
    rows = await (
        await conn.execute(
            "SELECT s.name FROM project_skills ps JOIN skills s ON s.id = ps.skill_id"
            " WHERE ps.project_id = %s AND s.enabled ORDER BY ps.position",
            (project_id,),
        )
    ).fetchall()
    return [r["name"] for r in rows]


async def branch(conn, name: str, project_id: int | None) -> list[dict]:
    """A domain skill with its parents, from the most general one; [] if not usable."""
    out: list[dict] = []
    row = await (await conn.execute(_ACTIVE + " WHERE s.name = %s", (name,))).fetchone()
    if row is None or row["axis"] != "domain" or not row["enabled"]:
        return []
    if not visible(row, project_id):
        return []
    for _ in range(2 * MAX_DEPTH):  # the tree is checked on save; this only bounds a walk
        if row["enabled"] and visible(row, project_id):
            out.append(row)
        if row["parent_id"] is None or len(out) >= MAX_DEPTH:
            break
        row = await (
            await conn.execute(_ACTIVE + " WHERE s.id = %s", (row["parent_id"],))
        ).fetchone()
    return out[::-1]


async def _source_kinds(conn, project_id: int | None) -> set[str]:
    """The kinds of enabled sources a run in this project may query."""
    rows = await (
        await conn.execute(
            "SELECT DISTINCT s.kind FROM sources s WHERE s.enabled AND ("
            " %s::bigint IS NULL"
            " OR NOT EXISTS (SELECT 1 FROM project_sources ps WHERE ps.source_id = s.id)"
            " OR EXISTS (SELECT 1 FROM project_sources ps WHERE ps.source_id = s.id"
            "  AND ps.project_id = %s))",
            (project_id, project_id),
        )
    ).fetchall()
    return {r["kind"] for r in rows}


async def branches(conn, names: list[str], project_id: int | None) -> list[dict]:
    """Up to BRANCHES_MAX usable branches, each from its most general skill; a
    skill two branches share comes once. The deepest skill of each branch is
    marked "leaf", so a helper can get the same branches again."""
    out: list[dict] = []
    seen: set[int] = set()
    taken = 0
    for name in dict.fromkeys(names):
        if taken >= BRANCHES_MAX:
            break
        found = await branch(conn, name, project_id)
        if not found:
            continue
        taken += 1
        for i, row in enumerate(found):
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            out.append({**row, "leaf": i == len(found) - 1})
    return out


async def for_step(
    conn,
    kind: str,
    project_id: int | None,
    domains: list[str] | None = None,
    *,
    task_kind: str = "analysis",
) -> list[dict]:
    """The skills a step of this kind gets: its domain branches, its role, its tools.

    `domains` are the skills the plan gave the step; without one (or with
    only ones the step may not use) the project's own skills are used. Role
    skills are those of the task's kind (`task_kind`) and of no kind.
    """
    chosen = await branches(conn, domains or [], project_id)
    if not chosen:
        chosen = await branches(conn, await project_skills(conn, project_id), project_id)
    role = await (
        await conn.execute(
            _ACTIVE + " WHERE s.axis = 'role' AND s.role = %s AND s.enabled"
            " AND (s.task_kind IS NULL OR s.task_kind = %s)"
            " AND (s.project_id IS NULL OR s.project_id = %s) ORDER BY s.name",
            (kind, task_kind, project_id),
        )
    ).fetchall()
    kinds = await _source_kinds(conn, project_id)
    tools = await (
        await conn.execute(
            _ACTIVE + " WHERE s.axis = 'tool' AND s.source_kind = ANY(%s) AND s.enabled"
            " AND (s.project_id IS NULL OR s.project_id = %s) ORDER BY s.name",
            (sorted(kinds), project_id),
        )
    ).fetchall()
    return [*chosen, *role, *tools]


def prompt_part(skills: list[dict], tools: bool = True) -> str:
    """What a step's system prompt says about its skills (a run without tools cannot read more)."""
    if not skills:
        return ""
    parts = [
        "\n\nYour skills: the method to follow in this work. Facts about the data are in "
        "the project memory; where a skill and the memory disagree on a fact, the memory wins."
    ]
    for s in skills:
        parts.append(f"\n## {s['name']}\n{s['body'].strip()}")
    more = [s["name"] for s in skills if s["has_reference"]] if tools else []
    if more:
        parts.append("\nLonger reference, open it with read_skill when needed: " + ", ".join(more))
    return "\n".join(parts)


def used(skills: list[dict]) -> list[dict]:
    """What a step records about its skills: names and versions, for the trace."""
    return [
        {"name": s["name"], "version": s["version"], "axis": s["axis"]}
        | ({"leaf": True} if s.get("leaf") else {})
        for s in skills
    ]


async def _read_skill(args: dict, ctx) -> dict:
    async with ctx.db.connection() as conn:
        run = await (
            await conn.execute("SELECT project_id FROM runs WHERE id = %s", (ctx.run_id,))
        ).fetchone()
        project_id = run["project_id"] if run else None
        row = await (
            await conn.execute(
                "SELECT s.name, s.enabled, s.project_id, s.version, v.summary, v.body, v.reference"
                " FROM skills s JOIN skill_versions v ON v.skill_id = s.id"
                " AND v.version = s.version WHERE s.name = %s",
                (args["name"].strip(),),
            )
        ).fetchone()
    if row is None or not row["enabled"] or not visible(row, project_id):
        raise ToolError(f'no skill "{args["name"].strip()}" here')
    return {
        "name": row["name"],
        "version": row["version"],
        "summary": row["summary"],
        "reference": row["reference"] or "(this skill has no longer reference)",
    }


READ_SKILL = Tool(
    "read_skill",
    "Open the longer reference of one of your skills (named in your instructions).",
    {
        "type": "object",
        "properties": {"name": {"type": "string", "description": "the skill's name"}},
        "required": ["name"],
    },
    _read_skill,
)


# ---- the owner's edits (Omniscient) ------------------------------------------------


class SkillError(Exception):
    """A skill edit that cannot be done; `status` is the HTTP status to answer with."""

    def __init__(self, code: str, status: int = 422):
        super().__init__(code)
        self.code, self.status = code, status


async def all_skills(conn) -> list[dict]:
    """Every skill with the text of the version in use."""
    rows = await (
        await conn.execute(
            "SELECT s.id, s.name, s.axis, s.parent_id, s.role, s.source_kind, s.project_id,"
            " s.task_kind, s.enabled, s.version, s.created_at, s.updated_at,"
            " v.summary, v.body, v.reference, p.name AS project,"
            " (SELECT max(version) FROM skill_versions x WHERE x.skill_id = s.id) AS versions,"
            " coalesce((SELECT array_agg(q.name ORDER BY q.name) FROM project_skills ps"
            "  JOIN projects q ON q.id = ps.project_id WHERE ps.skill_id = s.id), '{}')"
            " AS pinned_by"
            " FROM skills s JOIN skill_versions v ON v.skill_id = s.id AND v.version = s.version"
            " LEFT JOIN projects p ON p.id = s.project_id ORDER BY s.axis, s.name"
        )
    ).fetchall()
    return rows


async def _place(conn, skill_id: int | None, axis: str, parent_id: int | None) -> None:
    """A domain skill's parent must be a domain skill, with no loop and at most MAX_DEPTH levels."""
    if parent_id is None:
        return
    if axis != "domain":
        raise SkillError("only_domain_skills_have_a_parent")
    above, node = 0, parent_id
    while node is not None:
        if node == skill_id:
            raise SkillError("parent_makes_a_loop")
        row = await (
            await conn.execute("SELECT axis, parent_id FROM skills WHERE id = %s", (node,))
        ).fetchone()
        if row is None:
            raise SkillError("no_such_parent")
        if row["axis"] != "domain":
            raise SkillError("parent_is_not_a_domain_skill")
        above, node = above + 1, row["parent_id"]
        if above > MAX_DEPTH:
            break
    below = 0
    if skill_id is not None:  # the deepest chain of children under the skill moves along
        row = await (
            await conn.execute(
                "WITH RECURSIVE t(id, d) AS (SELECT id, 1 FROM skills WHERE parent_id = %s"
                " UNION ALL SELECT s.id, t.d + 1 FROM skills s JOIN t ON s.parent_id = t.id"
                " WHERE t.d < 10) SELECT coalesce(max(d), 0) AS d FROM t",
                (skill_id,),
            )
        ).fetchone()
        below = row["d"]
    if above + 1 + below > MAX_DEPTH:
        raise SkillError("tree_too_deep")


def _check_kind(
    axis: str, role: str | None, source_kind: str | None, task_kind: str | None = None
) -> None:
    if axis not in AXES:
        raise SkillError("bad_axis")
    if task_kind is not None and (axis != "role" or task_kind not in TASK_KINDS):
        raise SkillError("only_a_role_skill_has_a_task_kind")
    if (axis == "role") != (role is not None) or (role is not None and role not in ROLES):
        raise SkillError("a_role_skill_names_its_role")
    if (axis == "tool") != (source_kind is not None):
        raise SkillError("a_tool_skill_names_its_source_kind")


async def create(conn, body: dict) -> int:
    _check_kind(body["axis"], body.get("role"), body.get("source_kind"), body.get("task_kind"))
    await _place(conn, None, body["axis"], body.get("parent_id"))
    if await (
        await conn.execute("SELECT 1 FROM skills WHERE name = %s", (body["name"],))
    ).fetchone():
        raise SkillError("skill_exists", 409)
    row = await (
        await conn.execute(
            "INSERT INTO skills (name, axis, parent_id, role, source_kind, project_id, enabled,"
            " task_kind) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (
                body["name"],
                body["axis"],
                body.get("parent_id"),
                body.get("role"),
                body.get("source_kind"),
                body.get("project_id"),
                body.get("enabled", True),
                body.get("task_kind"),
            ),
        )
    ).fetchone()
    await conn.execute(
        "INSERT INTO skill_versions (skill_id, version, summary, body, reference, note)"
        " VALUES (%s, 1, %s, %s, %s, %s)",
        (row["id"], body["summary"], body["body"], body.get("reference", ""), "created"),
    )
    return row["id"]


TEXT = ("summary", "body", "reference")


async def update(conn, skill_id: int, body: dict) -> dict:
    """Change a skill: new text is a new version, put in use; other fields change in place."""
    skill = await (
        await conn.execute(
            "SELECT s.*, v.summary, v.body, v.reference FROM skills s JOIN skill_versions v"
            " ON v.skill_id = s.id AND v.version = s.version WHERE s.id = %s FOR UPDATE OF s",
            (skill_id,),
        )
    ).fetchone()
    if skill is None:
        raise SkillError("no_such_skill", 404)
    if "parent_id" in body:
        await _place(conn, skill_id, skill["axis"], body["parent_id"])
    if "task_kind" in body:
        _check_kind(skill["axis"], skill["role"], skill["source_kind"], body["task_kind"])
    version = skill["version"]
    text = {k: body[k] for k in TEXT if body.get(k) is not None}
    if any(text[k] != skill[k] for k in text):
        latest = await (
            await conn.execute(
                "SELECT max(version) AS v FROM skill_versions WHERE skill_id = %s", (skill_id,)
            )
        ).fetchone()
        version = latest["v"] + 1
        await conn.execute(
            "INSERT INTO skill_versions (skill_id, version, summary, body, reference, note)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            (
                skill_id,
                version,
                text.get("summary", skill["summary"]),
                text.get("body", skill["body"]),
                text.get("reference", skill["reference"]),
                (body.get("note") or "").strip()[:300],
            ),
        )
    await conn.execute(
        "UPDATE skills SET version = %s, enabled = %s, parent_id = %s, project_id = %s,"
        " task_kind = %s, updated_at = now() WHERE id = %s",
        (
            version,
            body["enabled"] if body.get("enabled") is not None else skill["enabled"],
            body["parent_id"] if "parent_id" in body else skill["parent_id"],
            body["project_id"] if "project_id" in body else skill["project_id"],
            body["task_kind"] if "task_kind" in body else skill["task_kind"],
            skill_id,
        ),
    )
    return {"version": version}


async def versions(conn, skill_id: int) -> list[dict]:
    return await (
        await conn.execute(
            "SELECT version, summary, body, reference, note, created_at FROM skill_versions"
            " WHERE skill_id = %s ORDER BY version DESC",
            (skill_id,),
        )
    ).fetchall()


async def use_version(conn, skill_id: int, version: int) -> None:
    """Go back (or forward) to a saved version."""
    found = await (
        await conn.execute(
            "SELECT 1 FROM skill_versions WHERE skill_id = %s AND version = %s",
            (skill_id, version),
        )
    ).fetchone()
    if found is None:
        raise SkillError("no_such_version", 404)
    await conn.execute(
        "UPDATE skills SET version = %s, updated_at = now() WHERE id = %s", (version, skill_id)
    )


async def delete(conn, skill_id: int) -> None:
    children = await (
        await conn.execute("SELECT 1 FROM skills WHERE parent_id = %s LIMIT 1", (skill_id,))
    ).fetchone()
    if children:
        raise SkillError("skill_has_children", 409)
    cur = await conn.execute("DELETE FROM skills WHERE id = %s", (skill_id,))
    if cur.rowcount != 1:
        raise SkillError("no_such_skill", 404)


async def pin(conn, project_id: int, skill_ids: list[int]) -> None:
    """Give a project its own domain skills, in order ([]: none)."""
    if len(skill_ids) > BRANCHES_MAX:
        raise SkillError("too_many_project_skills")
    if len(set(skill_ids)) != len(skill_ids):
        raise SkillError("a_skill_twice")
    project = await (
        await conn.execute("SELECT 1 FROM projects WHERE id = %s FOR UPDATE", (project_id,))
    ).fetchone()
    if project is None:
        raise SkillError("no_such_project", 404)
    for skill_id in skill_ids:
        skill = await (
            await conn.execute("SELECT axis, project_id FROM skills WHERE id = %s", (skill_id,))
        ).fetchone()
        if skill is None:
            raise SkillError("no_such_skill", 404)
        if skill["axis"] != "domain":
            raise SkillError("only_a_domain_skill_can_be_the_project_s")
        if not visible(skill, project_id):
            raise SkillError("the_skill_belongs_to_another_project")
    await conn.execute("DELETE FROM project_skills WHERE project_id = %s", (project_id,))
    for position, skill_id in enumerate(skill_ids, start=1):
        await conn.execute(
            "INSERT INTO project_skills (project_id, skill_id, position) VALUES (%s, %s, %s)",
            (project_id, skill_id, position),
        )


# ---- standard skills ---------------------------------------------------------------

STANDARD_DIR = Path(__file__).parent / "standard_skills"
_FIELDS = ("name", "axis", "parent", "role", "source_kind", "task_kind", "summary")


def _front(text: str) -> tuple[dict, str] | None:
    """A skill file's `---` header as {key: value} and the text after it; None
    without a header. Values are one line, or a YAML block (`>` or `|`) or
    plain lines indented under the key; nested keys (indented `a: b`) are skipped."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---", 3)
    if end < 0:
        return None
    head_text, body = text[4:end], text[end + 4 :]
    body = body.split("\n", 1)[1] if "\n" in body else ""
    head: dict[str, str] = {}
    key = None
    for line in head_text.split("\n"):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line[0] in " \t":
            if key is not None:  # a continued or block value
                head[key] = (head[key] + " " + line.strip()).strip()
            continue
        name, colon, value = line.partition(":")
        if not colon:
            key = None
            continue
        key, value = name.strip(), value.strip()
        if value in (">", "|", ">-", "|-", ">+", "|+"):
            value = ""
        elif len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        head[key] = value
    return head, body


def standard() -> list[dict]:
    """The standard skills shipped with Prophet (`standard_skills/*.md`), parents first.

    A file is a few `key: value` lines between `---` lines (name, axis,
    parent, role, source_kind, task_kind, summary), then the skill's text.
    """
    out = []
    for path in sorted(STANDARD_DIR.glob("*.md")):
        found = _front(path.read_text(encoding="utf-8"))
        if found is None:
            raise ValueError(f"{path.name}: no --- header")
        head, body = found
        for key in head:
            if key not in _FIELDS:
                raise ValueError(f"{path.name}: unknown field {key!r}")
        out.append({**head, "body": body.strip()})
    return _parents_first(out)


def _parents_first(out: list[dict]) -> list[dict]:
    """Skills ordered so that a parent named among them comes before its children."""
    names = {s["name"] for s in out}
    ordered: list[dict] = []
    while out:
        ready = [
            s
            for s in out
            if s.get("parent") in (None, "", *(o["name"] for o in ordered))
            or s.get("parent") not in names
        ]
        if not ready:  # a loop among the files: the rest goes in as it is
            ready = out
        ordered += ready
        out = [s for s in out if s not in ready]
    return ordered


async def add_standard(conn) -> dict:
    """Add the standard skills that are missing, by name. A skill with the same name
    is never changed, whatever its text: the owner's edits win."""
    have = {
        r["name"]: r["id"]
        for r in await (await conn.execute("SELECT id, name FROM skills")).fetchall()
    }
    added, kept = [], []
    for s in standard():
        if s["name"] in have:
            kept.append(s["name"])
            continue
        parent = have.get(s.get("parent")) if s.get("parent") else None
        have[s["name"]] = await create(
            conn,
            {
                "name": s["name"],
                "axis": s["axis"],
                "parent_id": parent,
                "role": s.get("role"),
                "source_kind": s.get("source_kind"),
                "task_kind": s.get("task_kind"),
                "summary": s["summary"],
                "body": s["body"],
            },
        )
        added.append(s["name"])
    return {"added": added, "kept": kept}


# ---- skills from files the owner drops on the Skills page --------------------------

IMPORT_FILES_MAX = 300
SOURCE_KINDS = ("clickhouse", "postgres", "mssql", "files")
NAME_MAX = 48


def _slug(name: str) -> str:
    """A skill name from any title: a-z, 0-9 and -, at most NAME_MAX characters."""
    out, dash = [], False
    for ch in name.strip().lower():
        if "a" <= ch <= "z" or "0" <= ch <= "9":
            out.append(ch)
            dash = False
        elif out and not dash:
            out.append("-")
            dash = True
    return "".join(out)[:NAME_MAX].strip("-")


def _from_files(files: list[dict]) -> tuple[list[dict], list[dict]]:
    """Skills read from files, and the files that are not skills.

    A skill file has a `---` header with at least a summary (or a
    description), as the standard skills and Agent Skills (SKILL.md) have.
    A SKILL.md is named after its folder unless its header names it; the
    other text files in that folder without a header of their own (but a
    licence) are its reference, which an agent opens with read_skill.
    """
    by_path = {}
    for f in files:
        path = "/".join(p for p in f["path"].replace("\\", "/").split("/") if p not in ("", "."))
        by_path[path or "file"] = f["text"]
    parsed = {path: _front(text) for path, text in by_path.items()}
    folders = sorted(
        (p.rpartition("/")[0] for p in by_path if p.rpartition("/")[2].lower() == "skill.md"),
        key=len,
        reverse=True,
    )

    def folder_of(path: str) -> str | None:
        return next((d for d in folders if d == "" or path.startswith(d + "/")), None)

    found, others = [], []
    references: dict[str, list[str]] = {}
    for path in by_path:
        folder, _, file = path.rpartition("/")
        if file.lower() == "skill.md":
            continue
        if parsed[path] is None and folder_of(path) is not None:
            if not file.lower().startswith(("license", "licence")):  # not help for an agent
                references.setdefault(folder_of(path), []).append(path)
        elif parsed[path] is None:
            others.append({"path": path, "reason": "not_a_skill_file"})
    for path in by_path:
        if parsed[path] is None:
            continue
        head, body = parsed[path]
        folder, _, file = path.rpartition("/")
        own = file.lower() == "skill.md"
        default = folder.rpartition("/")[2] if own else file.rsplit(".", 1)[0]
        skill = {
            "path": path,
            "name": _slug(head.get("name") or default),
            "axis": head.get("axis") or "domain",
            "parent": _slug(head.get("parent", "")) or None,
            "role": head.get("role") or None,
            "source_kind": head.get("source_kind") or None,
            "task_kind": head.get("task_kind") or None,
            "summary": " ".join((head.get("summary") or head.get("description") or "").split()),
            "body": body.strip(),
            "reference": "",
            "notes": [],
        }
        if own:
            parts, left, size = [], [], 0
            for ref in sorted(references.get(folder, [])):
                piece = f"## {ref[len(folder) + 1 :] if folder else ref}\n\n{by_path[ref].strip()}"
                if size + len(piece) + 2 > REFERENCE_LIMIT:
                    left.append(ref)
                    continue
                parts.append(piece)
                size += len(piece) + 2
            skill["reference"] = "\n\n".join(parts)
            if left:
                skill["notes"].append({"note": "reference_files_left_out", "files": left})
        found.append(skill)
    return found, others


async def import_files(conn, files: list[dict]) -> dict:
    """Add the skills in these files ({path, text}); a skill whose name exists is
    never changed. Each skill is added on its own: one that cannot be added is
    listed with the reason and the others still go in. A parent named in a
    file is looked up by name among the skills here and those added with it."""
    if len(files) > IMPORT_FILES_MAX:
        raise SkillError("too_many_files")
    found, skipped = _from_files(files)
    have = {
        r["name"]: r
        for r in await (await conn.execute("SELECT id, name, axis FROM skills")).fetchall()
    }
    added = []
    for s in _parents_first(found):
        why = None
        if not s["name"]:
            why = "no_name"
        elif not s["summary"]:
            why = "no_summary"
        elif not s["body"]:
            why = "no_method"
        elif len(s["body"]) > BODY_LIMIT:
            why = "method_too_long"
        elif s["source_kind"] is not None and s["source_kind"] not in SOURCE_KINDS:
            why = "bad_source_kind"
        elif s["name"] in have:
            why = "skill_exists"
        if why:
            skipped.append({"path": s["path"], "name": s["name"], "reason": why})
            continue
        notes = s["notes"]
        if len(s["summary"]) > SUMMARY_LIMIT:
            s["summary"] = s["summary"][: SUMMARY_LIMIT - 1].rstrip() + "…"
            notes.append({"note": "summary_shortened"})
        parent = have.get(s["parent"]) if s["parent"] else None
        if s["parent"] and parent is None:
            notes.append({"note": "parent_not_found", "parent": s["parent"]})
        body = {k: s[k] for k in ("name", "axis", "role", "source_kind", "task_kind")}
        body |= {"summary": s["summary"], "body": s["body"], "reference": s["reference"]}
        body["parent_id"] = parent["id"] if parent and s["axis"] == "domain" else None
        try:
            async with conn.transaction():  # a savepoint: a failed skill leaves the rest
                skill_id = await create(conn, body)
        except SkillError as exc:
            skipped.append({"path": s["path"], "name": s["name"], "reason": exc.code})
            continue
        have[s["name"]] = {"id": skill_id, "name": s["name"], "axis": s["axis"]}
        added.append({"path": s["path"], "name": s["name"], "id": skill_id, "notes": notes})
    return {"added": added, "skipped": skipped}
