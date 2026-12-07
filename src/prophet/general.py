"""The General task kind: work over material (text, notes, files) and answer in words.

Analysis (`tasks.py`) answers with numbers from SQL. General reads material
and answers with quotes. A 27B model cannot hold a big material in its
context, so code, not the model, keeps the size and the coverage:

1. inventory: the material in parts, with sizes, before anything is read;
2. plan: when the goal asks to find something, the model may first name
   words to search for; code searches the parts (files on their nodes) and
   keeps only those with a line found, the report lists the rest;
   then the model groups the parts by meaning into steps; code refuses a
   step that would not fit half of the step model's context or a part that
   no step reads, and after one refused plan splits by size itself;
3. steps, side by side: each reads only its own parts (read_material
   refuses others) and writes a result where every claim has a quote and
   its place;
4. code checks every quote against the material, one redo when one is not
   there;
5. the results are combined in levels when together they do not fit;
6. code lists what no step read;
7. a short review, then the report, with code's findings added.

The goal text itself is the first material: a goal longer than
GOAL_INLINE is shown to every step only by its head and read in parts.
"""

from __future__ import annotations

import asyncio
import functools
import json
import re

from prophet import context, images
from prophet.db import json_text
from prophet.tools import Tool, ToolError

GOAL_INLINE = 3000  # a longer goal is material: steps see its head and read the rest
GOAL_HEAD = 1200
PART_CHARS = 12000  # the most of one inventory part, so one read returns it whole
PICTURE_CHARS = 6000  # what a picture part counts for, about its tokens as characters
LONG_LINE = 1000  # characters per line on average: machine-made text (minified, dumps)
STEP_SHARE = 0.5  # of the step model's message budget for its material
QUOTE_MIN_WORDS = 4
NOTES_SHOWN = 5  # struck quotes listed under a report; the steps keep them all
LINE_SLACK = 10  # lines a quote may be off: models count lines loosely
MAX_LEVELS = 3
SEARCH_TEXTS = 3  # words or phrases the planner may search the material for
HITS_LISTED = 10  # lines found shown for one part in the plan and to its step
READ = "read_material"

PLAN = """\
The owner's goal:
{goal}

The material for this goal, in parts (read nothing now, you see only the names \
and sizes):
{inventory}

Make a plan: split the material into steps by meaning (for example by topic, \
by meeting, by part of a project), so that each step reads its own parts and \
answers its share of the goal. A separate worker does each step; it sees the \
goal, its own step and its own parts only, so write in the step what to look \
for and what to write down. A step may read at most {budget} characters of \
material in all; parts that belong together go into one step when they fit. \
Every part goes into exactly one step: the owner chose this material, so no \
part is skipped, even one that looks repetitive. At most {max_steps} steps. \
After the steps the task combines their results itself, so do not add a step \
that only sums up.
{search}{skills}
Answer with JSON only, no explanations, for example:
{{"steps": [{{"title": "short", "instructions": "what to find and write down", \
"material": ["G1", "G2"]}}, {{"title": "...", "instructions": "...", \
"material": ["G3"]}}]}}
"""

PLAN_SEARCH = """
If the goal asks to find particular things in the material (a function, a \
name, every place that mentions something), and not to describe or sum up all \
of it, narrow the material first: answer only {{"search": ["word or phrase"]}} \
with at most {most} plain words or phrases, any case; a line with any of them \
counts. Code keeps the parts with such a line, shows you where it is in each, \
and asks you for the plan again; the parts without one are left out, and the \
report says so. When the goal is about all of the material, do not search.{must}
"""

SEARCH_MUST = """ The material is too big to read whole in {max_steps} steps, so search \
first; without a search the task stops."""

PLAN_SKILLS = """
Skills give a step the method of a field; a skill includes the ones above it. \
Give a step "skills": a list with the name of the most specific skill below \
that fits it, at most {most}; leave it out when none fits.
{lines}
"""

STEP = """\
The task's goal:
{goal}

Your step {n} of {total}: {title}
What to do: {instructions}

{material}

Work only from the material and from what your tools return; never from \
memory or guesses. Read your parts with {read}. At the end write the step's \
result, starting with the word "Result": the findings that answer your step, \
each with its evidence. Evidence is a short exact quote from the material in \
double quotes, word for word, followed by its place in brackets: the part and \
the line, for example "we move the launch to May" (G2:14), or (goal) for the \
goal's own text, or (tool: name) for what a tool returned. Code checks every \
quote against the material: a quote that is not there word for word is \
struck. Keep what you saw apart from what you conclude, and say what you did \
not find. If something only the owner can answer blocks the step, ask the \
owner (ask_owner) instead of guessing.
"""

SHORT = """\
The owner's goal:
{goal}

{material}

Do what the goal asks, working only from the material, the project's notes \
and what your tools return; never from memory or guesses. Write the answer, \
starting with the word "Result". Back every finding with a short exact quote \
in double quotes, word for word, followed by its place in brackets: \
"we move the launch to May" (G2:14), or (goal) for the goal's own text, or \
(tool: name) for what a tool returned. Code checks every quote against the \
material: a quote that is not there word for word is struck. Say what you did \
not find. If something only the owner can answer blocks you, ask the owner \
(ask_owner) instead of guessing.
"""

REDO = """

---
Code checked your result's quotes against the material and found these \
problems:
{problems}

Your result was:
{earlier}

Open the parts again ({read}), fix or drop each of these quotes and the \
claims that rest on them, and write the whole result again, starting with \
the word "Result"."""

COMBINE = """\
The task's goal:
{goal}

Results of the steps the workers did{part}:
{results}

You combine these results into one answer to the goal. Lead with what is \
central to the goal and particular to this material (for a description: what \
it is for and what sets it apart), before general background. When the goal \
asks for several things, answer each of them. Result, starting with the word \
"Result":
- the answer to the goal;
- the findings it rests on, each with its quotes and places exactly as the \
steps gave them (copy them, do not reword a quote);
- where steps disagree: both readings with their quotes;
- what stays open or was not found.
Do not add findings no step made.
"""

REVIEW = """\
The task's goal:
{goal}

Results of the steps:
{results}

The combined answer to review:
{combined}

Checks done in code (facts, not opinions):
{audit}

You are the reviewer. You re-check, you do not research: open at most 6 \
places in the material ({read}) where a main conclusion rests on them. Look \
for claims with no quote behind them, quotes that do not say what the claim \
says, steps that contradict each other, and guesses written as facts. Result, \
starting with the word "Result", in four parts:
- "Confirmed:" conclusions that hold up, with their quotes;
- "Disputed:" each finding you doubt, your objection and what would settle it;
- "Not backed:" claims with no quote or a quote that does not hold;
- "Questions:" for the owner.
"""

REPORT = """\
The owner's goal:
{goal}

{answer}

The reviewer's remarks:
{review}

Checks done in code:
{audit}

Write the report for the owner, in the language of the goal: a short answer \
to the goal first, led by what is central to the goal and particular to this \
material rather than general background, then the findings with their quotes \
and places, covering each thing the goal asks for (say plainly which were not \
found), what is disputed or stayed unclear, and questions for the owner. \
Leave out only what the reviewer lists as not backed and the quotes code \
struck. Say plainly which material was not read. You have no tools: use only what is above.
"""

SHORT_REPORT = """\
The owner's goal:
{goal}

The answer:
{answer}

Checks done in code:
{audit}

Write the final answer for the owner, in the language of the goal: the \
answer first, with the quotes and places that back it. Leave out the quotes \
code struck and anything that rests only on them. You have no tools: use \
only what is above.
"""

FINISH_PLAN = (
    'Answer only with the JSON plan in the format {"steps": [{"title": "...", '
    '"instructions": "...", "material": ["G1"]}]}, '
    "no explanations. Every part goes into exactly one step, none is skipped; a step reads "
    "at most "
    "{budget} characters of material; at most {max_steps} steps."
)


class PlanError(Exception):
    """The planner's answer cannot be used as it is: the reason goes back to it."""


# ---- inventory ---------------------------------------------------------------


def _blocks(text: str) -> list[str]:
    """The text's blocks: paragraphs, cut further when one is longer than a part."""
    out = []
    for block in re.split(r"\n\s*\n", text):
        while len(block) > PART_CHARS:
            cut = block.rfind("\n", 0, PART_CHARS)
            cut = cut if cut > PART_CHARS // 2 else PART_CHARS
            out.append(block[:cut])
            block = block[cut:].lstrip("\n")
        if block.strip():
            out.append(block)
    return out


def _name(text: str) -> str:
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    first = first.lstrip("#*-• ").strip()
    return first[:80] + ("…" if len(first) > 80 else "")


def inventory(goal: str) -> list[dict]:
    """The goal's own material in parts of at most PART_CHARS, keeping paragraphs whole.

    A goal short enough to show whole to every step has no parts. Each part
    knows its first line in the goal, so a quote's line number can be
    checked; a part starts on a heading or a blank line where it can.
    """
    if len(goal) <= GOAL_INLINE:
        return []
    parts: list[str] = []
    for block in _blocks(goal):
        heading = re.match(r"\s*(#|\*\*|[A-ZА-ЯЁ][^\n]{0,60}:\s*$)", block)
        if (
            parts
            and len(parts[-1]) + 2 + len(block) <= PART_CHARS
            and not (heading and len(parts[-1]) > PART_CHARS // 3)
        ):
            parts[-1] += "\n\n" + block
        else:
            parts.append(block)
    return [
        {"id": f"G{i}", "name": _name(p) or f"part {i}", "chars": len(p), "text": p}
        for i, p in enumerate(parts, start=1)
    ]


def head(goal: str) -> str:
    """What every step sees of the goal: all of a short goal, the head of a long one."""
    if len(goal) <= GOAL_INLINE:
        return goal
    cut = goal.rfind("\n", 0, GOAL_HEAD)
    cut = cut if cut > GOAL_HEAD // 2 else GOAL_HEAD
    # Name the parts there are: "G1, G2 …" for a one-part goal made task #86's
    # model think the list in it was cut off.
    ids = [p["id"] for p in inventory(goal)]
    named = ids[0] if len(ids) == 1 else f"{ids[0]} to {ids[-1]}"
    return (
        goal[:cut].rstrip() + f"\n[… the goal goes on: {len(goal) - cut} more characters. "
        f"Nothing is cut: the whole goal is also in the material, as part{'s' * (len(ids) > 1)} "
        f"{named}]"
    )


def listing(items: list[dict]) -> str:
    return "\n".join(
        f"- {i['id']}: {i['name']} ({i['chars']} characters)" + _found_at(i) for i in items
    )


def _found_at(item: dict) -> str:
    hits = item.get("hits")
    if not hits:
        return ""
    shown = ", ".join(map(str, hits[:HITS_LISTED]))
    more = f" and {len(hits) - HITS_LISTED} more" if len(hits) > HITS_LISTED else ""
    return f"; the search found lines {shown}{more}"


def step_budget(num_ctx: int) -> int:
    """Characters of material one step may read: half of its model's message budget."""
    return max(PART_CHARS, int(context.budget(num_ctx) * STEP_SHARE))


# ---- plan --------------------------------------------------------------------


def parse_plan(text: str, items: list[dict], budget: int, max_steps: int) -> dict:
    """The planner's steps and skipped parts; a plan that breaks the rules is a PlanError.

    Code keeps the size and the coverage: a step over `budget`, a part named
    twice or not at all, an unknown part, too many steps.
    """
    from prophet.tasks import loose_json  # the same forgiving JSON reader

    data = loose_json(text or "")
    steps = data.get("steps") if isinstance(data, dict) else None
    if not isinstance(steps, list) or not steps:
        raise PlanError("the plan is not JSON with steps")
    known = {i["id"]: i for i in items}
    seen: dict[str, int] = {}
    problems: list[str] = []
    out = []
    for n, step in enumerate(steps, start=1):
        if not isinstance(step, dict) or not str(step.get("title") or "").strip():
            raise PlanError(f"step {n} has no title")
        material = step.get("material") or []
        material = [material] if isinstance(material, str) else material
        material = [str(m).strip().upper() for m in material if str(m).strip()]
        for m in material:
            if m not in known:
                problems.append(f"step {n} names an unknown part {m}")
            elif m in seen:
                problems.append(f"{m} is in step {seen[m]} and in step {n}")
            else:
                seen[m] = n
        size = sum(known[m]["chars"] for m in material if m in known)
        if size > budget:
            problems.append(f"step {n} reads {size} characters, at most {budget} fit: split it")
        named = step.get("skills", step.get("skill"))
        named = [named] if isinstance(named, str) else named if isinstance(named, list) else []
        out.append(
            {
                "title": str(step["title"]).strip()[:200],
                "instructions": str(step.get("instructions") or "").strip()[:2000],
                "material": list(dict.fromkeys(m for m in material if m in known)),
                "skills": [x.strip().lower()[:48] for x in named if isinstance(x, str)][:2],
            }
        )
    # The owner chose the material: the planner may not leave a part unread. What
    # cannot be read (binary, machine-made) code leaves out before the plan.
    skipped = [
        str(s.get("part", "")).upper()
        for s in ((data.get("skip") or []) if isinstance(data, dict) else [])
        if isinstance(s, dict)
    ]
    left = [i for i in known if i not in seen]
    if left:
        problems.append(
            "no step reads "
            + ", ".join(left)
            + ": every part goes into a step"
            + (", none may be skipped" if set(skipped) & set(left) else "")
        )
    skip: dict[str, str] = {}
    if len(out) > max_steps:
        problems.append(f"the plan has {len(out)} steps, at most {max_steps} are allowed")
    if problems:
        raise PlanError("; ".join(problems))
    return {"steps": out, "skip": skip}


def parse_search(text: str | None) -> list[str] | None:
    """The planner's search, when it answered with one instead of steps; else None."""
    from prophet.tasks import loose_json

    data = loose_json(text or "")
    if not isinstance(data, dict) or "search" not in data or data.get("steps"):
        return None
    texts = data["search"]
    texts = [texts] if isinstance(texts, str) else texts
    if not isinstance(texts, list):
        raise PlanError('"search" is a list of words or phrases')
    texts = list(dict.fromkeys(str(t).strip()[:200] for t in texts if str(t).strip()))
    if not 1 <= len(texts) <= SEARCH_TEXTS:
        raise PlanError(f'"search" has 1 to {SEARCH_TEXTS} words or phrases')
    if any(len(t) < 2 for t in texts):
        raise PlanError("a word to search for has at least 2 characters")
    return texts


async def search_items(
    folders, files: list[dict] | None, items: list[dict], texts: list[str]
) -> tuple[dict[str, list[int]] | None, str]:
    """The lines of each part that have one of `texts` (any case), numbered as its
    step reads the part; or None and why the search cannot narrow the material.

    The goal's parts are searched here, files on their nodes.
    """
    from prophet.folders import SEARCH_HITS

    needles = [t.casefold() for t in texts]
    hits: dict[str, list[int]] = {}
    for i in items:
        if "file" not in i:
            found = [
                n
                for n, line in enumerate(i["text"].splitlines(), start=1)
                if any(t in line.casefold() for t in needles)
            ]
            if found:
                hits[i["id"]] = found
    by_file: dict[tuple[str, str], list[dict]] = {}
    for i in items:
        if "file" in i:
            by_file.setdefault((i["node"], i["file"]), []).append(i)
    for entry in files or []:
        try:
            got = await folders.search(entry["node"], entry["path"], texts, 0, SEARCH_HITS)
        except ToolError as exc:
            return None, f"the search could not run on {entry['node']} ({exc})"
        if got.get("more"):
            return None, f"the search found over {SEARCH_HITS} lines, too many to narrow"
        root = got["root"].rstrip("/\\")
        for h in got["hits"]:
            for i in by_file.get((entry["node"], f"{root}/{h['path']}"), []):
                if i["from"] <= h["line"] <= i["to"]:
                    hits.setdefault(i["id"], []).append(h["line"] - i["from"] + 1)
    return {k: sorted(set(v)) for k, v in hits.items()}, ""


def by_size(items: list[dict], budget: int) -> list[list[str]]:
    """Parts packed in their order into steps of at most `budget` characters."""
    groups: list[list[str]] = []
    size = 0
    for item in items:
        if groups and size + item["chars"] <= budget:
            groups[-1].append(item["id"])
            size += item["chars"]
        else:
            groups.append([item["id"]])
            size = item["chars"]
    return groups


def split_plan(plan: dict | None, items: list[dict], budget: int) -> dict:
    """The plan code makes when the planner's was refused twice: its steps that
    fit are kept, the rest of the material is packed by size."""
    steps, skip, used = [], {}, set()
    known = {i["id"]: i for i in items}
    for step in (plan or {}).get("steps", []):
        material = [m for m in step["material"] if m in known and m not in used]
        if material and sum(known[m]["chars"] for m in material) <= budget:
            steps.append({**step, "material": material})
            used.update(material)
    rest = [i for i in items if i["id"] not in used]
    for group in by_size(rest, budget):
        names = ", ".join(group)
        steps.append(
            {
                "title": f"Read {names}",
                "instructions": "Find in these parts everything that answers the goal.",
                "material": group,
                "skills": [],
            }
        )
    return {"steps": steps, "skip": skip}


def needed_steps(items: list[dict], budget: int) -> int:
    return len(by_size(items, budget)) if items else 1


# ---- quotes ------------------------------------------------------------------

# A quote in «», “” or "" (each pair on its own, so «a "b" c» is one quote with
# straight quotes inside, as code and chats often have), then its place.
_QUOTE = re.compile(
    r"(?:«(?P<g>[^«»\n]{8,400})»|“(?P<c>[^“”\n]{8,400})”|„(?P<l>[^„“”\n]{8,400})[“”]"
    r"|\"(?P<s>[^\"\n]{8,400})\")\s*(?:\((?P<place>[^()\n]{1,40})\))?"
)
# A span between two quotes holds a place of its own: it is the text around
# quotes, not a quote.
_CITES = re.compile(r"\(\s*(?:[GF]\d+|goal|tool)\b", re.I)
_MARKS = re.compile(r"`+|\*\*|__")
_PLACE_IN = re.compile(r"\b[GF]\d+:\d+")  # a place inside: text between two quotes
_ESCAPED = re.compile(r"\\\\")  # a backslash doubled as JSON or a string literal has it
# One string written over several lines of code ("SELECT …"\n    " FROM …", or
# 'a … '\n    "… b"): a quote gives it as one line.
_JOIN = re.compile(r"""["'][ \t]*\n\s*(?:[rbfuRBFU]{1,2})?["']""")
# A comment over several lines of code (# …, // …, * …, -- …): a quote gives it
# as one sentence, without the marks that start each line.
_COMMENT = re.compile(r"(?m)^[ \t]*(?:#+|//+|\*+|--)[ \t]?")
# Lines of a quote given on one line, " / " between them.
_LINES = re.compile(r"\s+/\s+")
_SPACE = re.compile(r"\s+")
_DASH = str.maketrans({"—": "-", "–": "-", "’": "'", "‘": "'", "ё": "е", "Ё": "Е"})


def _norm(text: str) -> str:
    """For comparing quotes: spaces, case, dashes, markdown marks (`code`,
    **bold**), doubled backslashes and strings split over lines of code aside,
    on both sides."""
    text = _ESCAPED.sub("\\\\", _JOIN.sub("", text.translate(_DASH)))
    return _SPACE.sub(" ", _MARKS.sub("", text)).strip().casefold()


@functools.lru_cache(maxsize=256)
def _forms(text: str) -> tuple[str, str]:
    """A text as quotes are compared with it: as it is, and with the marks
    that start comment lines taken out."""
    return _norm(text), _norm(_COMMENT.sub("", text))


def _holds(fragments: list[str], text: str) -> bool:
    """Every fragment is in the text word for word, as it is or as comments
    read without their marks; failing that, with the quote's " / " taken
    as the ends of lines it joined."""
    whole, bare = _forms(text)
    for pieces in (fragments, [p for f in fragments for p in _LINES.split(f) if p.strip()]):
        if all(_norm(p) in whole for p in pieces):
            return True
        if all(_forms(p)[1] in bare for p in pieces):
            return True
    return False


def _broken(words: str) -> bool:
    """A piece cut out of a longer quote by straight quotes inside it, as code
    has (`f("a b")`): it ends on an opening bracket or "=", or starts on a
    closing one. Such a piece proves nothing either way."""
    return words[-1] in "([{=,\\" or words[0] in ")]},;:" or bool(_PLACE_IN.search(words))


def quotes(result: str) -> list[dict]:
    """The quotes a result gives as evidence: words in quotes with a place in brackets.

    Short quoted words (a name, a term) are not evidence and are left alone.
    """
    out = []
    for m in _QUOTE.finditer(result or ""):
        words = next(g for g in m.group("g", "c", "l", "s") if g is not None).strip()
        if len(words.split()) < QUOTE_MIN_WORDS or _CITES.search(words):
            continue
        if m.group("s") is not None and _broken(words):
            continue
        place = (m.group("place") or "").strip()
        out.append({"quote": words, "place": place})
    return out


def _line_of(text: str, fragment: str) -> int | None:
    """The line (from 1) of the text where the normalized fragment starts, or None."""
    flat, starts = [], []
    for n, line in enumerate(text.splitlines(), start=1):
        starts.append((len("\n".join(flat)), n))
        flat.append(line)
    joined = _norm("\n".join(flat))
    pos = joined.find(_norm(fragment))
    if pos < 0:
        return None
    # Map the position back to a line, roughly: normalizing shortens spaces only.
    line = 1
    for offset, n in starts:
        if len(_norm("\n".join(flat)[:offset])) <= pos:
            line = n
    return line


def check_quotes(result: str, items: list[dict], goal: str, seen: list[str]) -> list[str]:
    """What is wrong with a result's quotes: each one must be in the material word
    for word (spaces, case and dashes aside), in the part and near the line it names.

    `seen` is the other text the task's tools returned (node tools): a quote
    that is there and names no part holds.
    """
    known = {i["id"]: i for i in items}
    problems = []
    for q in quotes(result):
        fragments = [f for f in re.split(r"\s*(?:…|\.\.\.)\s*", q["quote"]) if f.strip()]
        place = q["place"]
        m = re.match(r"(?i)\s*([GF]\d+)\s*(?::\s*(\d+))?", place)
        part = m.group(1).upper() if m else None
        line = int(m.group(2)) if m and m.group(2) else None
        short = q["quote"] if len(q["quote"]) <= 120 else q["quote"][:117] + "…"
        if part and part not in known:
            problems.append(f'"{short}" names {part}, and there is no such part')
            continue
        where = known[part].get("text") if part else None
        if where is not None:
            if _holds(fragments, where):
                if line is not None:
                    found = _line_of(where, fragments[0])
                    if found is not None and abs(found - line) > LINE_SLACK:
                        problems.append(f'"{short}" is at {part}:{found}, not {part}:{line}')
                continue
            other = next(
                (i["id"] for i in items if _holds(fragments, i.get("text", ""))),
                None,
            )
            problems.append(
                f'"{short}" is in {other}, not in {part}'
                if other
                else f'"{short}" is not in {part} word for word'
            )
            continue
        pool = [goal, *(i.get("text", "") for i in items), *seen]
        if not any(_holds(fragments, t) for t in pool):
            problems.append(f'"{short}" is not in the material or any tool result word for word')
    return problems


# ---- combining in levels -------------------------------------------------------


def batches(parts: list[str], room: int) -> list[list[str]]:
    """Results grouped in order so each group fits `room` characters (a result
    longer than the room is a group of its own)."""
    groups: list[list[str]] = []
    size = 0
    for p in parts:
        if groups and size + len(p) + 2 <= room:
            groups[-1].append(p)
            size += len(p) + 2
        else:
            groups.append([p])
            size = len(p)
    return groups


# ---- the tool ----------------------------------------------------------------


def read_material_tool(folders) -> Tool:
    """read_material: a part of the goal, or of a file on a node (through `folders`)."""

    async def run(args: dict, ctx) -> dict:
        part = str(args.get("part", "")).strip().upper()
        async with ctx.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT t.id, t.inventory, r.state->>'parent_run' AS parent"
                    " FROM runs r JOIN tasks t ON t.conversation_id = r.conversation_id"
                    " WHERE r.id = %s",
                    (ctx.run_id,),
                )
            ).fetchone()
            if row is None or not row["inventory"]:
                raise ToolError("there is no material in this run")
            own = await (
                await conn.execute(
                    "SELECT material FROM task_steps WHERE task_id = %s AND run_id IN (%s, %s)"
                    " AND material IS NOT NULL",
                    (row["id"], ctx.run_id, int(row["parent"]) if row["parent"] else ctx.run_id),
                )
            ).fetchone()
        items = {i["id"]: i for i in row["inventory"]}
        if part not in items:
            raise ToolError(f"no part {part!r}; the parts are " + ", ".join(items))
        if own is not None and part not in own["material"]:
            raise ToolError(
                f"{part} belongs to another step; this step reads " + ", ".join(own["material"])
            )
        item = items[part]
        if item.get("picture"):  # shown to the model after this result (images.py)
            return {
                "part": part,
                "name": item["name"],
                "note": "a picture: it is attached after this result. Say what it shows; "
                "it has no lines to quote.",
                "_images": [{"node": item["node"], "path": item["file"]}],
            }
        text = item["text"] if "text" in item else await file_text(folders, item)
        lines = text.splitlines()
        numbered = "\n".join(f"{n}| {line}" for n, line in enumerate(lines, start=1))
        return {"part": part, "name": item["name"], "lines": len(lines), "text": numbered}

    return Tool(
        READ,
        'Read one part of the task\'s material, whole, with line numbers ("14| text"). '
        "Cite a quote from it as (G2:14) or (F3:14). A step reads only its own parts.",
        {
            "type": "object",
            "properties": {
                "part": {"type": "string", "description": "the part, for example G2 or F3"}
            },
            "required": ["part"],
        },
        run,
        concurrent=True,
    )


# ---- files on nodes ------------------------------------------------------------


def _hidden(path: str) -> bool:
    """A path in a folder that starts with a dot somewhere: .DS_Store, .git/…"""
    return any(part.startswith(".") for part in path.split("/"))


async def file_items(folders, files: list[dict]) -> tuple[list[dict], list[str]]:
    """Parts F1, F2 … for the files a task reads on nodes, and what was left out.

    A text file is one part, or several by lines when it is bigger than
    PART_CHARS; a file given with lines (`entry["lines"]`) only over those
    lines. Parts keep no text: a step reads it from the node when it needs it
    (`file_text`).
    """
    from prophet.folders import READ_MAX

    items, left, seen = [], [], set()
    for entry in files:
        found = await folders.listing(entry["node"], entry["path"])
        base = found["root"]
        lines = entry.get("lines")  # [first, last or None]: only these lines of one file
        if lines and len(found["files"]) != 1:
            left.append(f"{entry['node']}:{entry['path']} (lines are for one file, not a folder)")
            continue
        for f in found["files"]:
            where = f"{entry['node']}:{f['path']}"
            full = f"{entry['node']}:{base.rstrip('/')}/{f['path']}"  # for what is left out
            named = entry["path"].rstrip("/").rsplit("/", 1)[-1]
            if _hidden(f["path"]) and not _hidden(named):
                continue  # a folder's .DS_Store, .git and the like are not material (#117)
            key = (entry["node"], base, f["path"], tuple(lines or ()))
            if key in seen:
                continue  # named twice, e.g. a folder and a file in it: read once
            seen.add(key)
            if f.get("document"):  # PDF or .docx: the node takes the text out when read
                try:
                    f = {**f, **await _document_size(folders, entry["node"], base, f["path"])}
                except ToolError as exc:
                    left.append(f"{full} ({exc})")
                    continue
            if images.is_image(f["path"]):  # a picture: one part, shown to the step's model
                items.append(
                    {
                        "id": f"F{len(items) + 1}",
                        "name": f"{where} (picture)",
                        "chars": PICTURE_CHARS,
                        "node": entry["node"],
                        "file": base.rstrip("/") + "/" + f["path"],
                        "picture": True,
                    }
                )
                continue
            if "lines" not in f:
                left.append(f"{full} (binary or too big)")
                continue
            if not f["chars"]:
                continue
            per_line = f["chars"] // max(f["lines"], 1)
            if per_line > LONG_LINE:
                left.append(f"{full} (machine-made: {per_line} characters a line)")
                continue
            low, high = 1, f["lines"]
            if lines:
                low, high = lines[0], min(lines[1] or high, high)
                if low > high:
                    left.append(f"{full} (has {f['lines']} lines, none from line {low})")
                    continue
            n = high - low + 1
            chars = round(f["chars"] * n / f["lines"])
            count = max(-(-chars // PART_CHARS), -(-n // READ_MAX), 1)
            per = -(-n // count)
            for k in range(count):
                first, last = low + k * per, min(low + (k + 1) * per - 1, high)
                if first > last:
                    break
                name = where if count == 1 and not lines else f"{where} lines {first}-{last}"
                items.append(
                    {
                        "id": f"F{len(items) + 1}",
                        "name": name,
                        "chars": round(f["chars"] * (last - first + 1) / f["lines"]),
                        "node": entry["node"],
                        "file": base.rstrip("/") + "/" + f["path"],
                        "from": first,
                        "to": last,
                    }
                )
        if found.get("more"):
            left.append(f"{entry['node']}:{entry['path']} has more files than one listing gives")
    return items, left


async def _document_size(folders, node: str, base: str, path: str) -> dict:
    """Characters and lines of a document's text, read once through the node."""
    from prophet.folders import READ_MAX

    file = base.rstrip("/") + "/" + path
    chars, lines, offset = 0, 0, 1
    while True:
        got = await folders.read(node, file, offset, READ_MAX)
        part = got.get("lines") or []
        chars += sum(len(x) + 1 for x in part)
        lines += len(part)
        offset += len(part)
        if not part or offset > (got.get("total_lines") or 0):
            return {"chars": chars, "lines": lines}


async def file_text(folders, item: dict) -> str:
    if folders is None:
        raise ToolError("files cannot be read here")
    got = await folders.read(
        item["node"], item["file"], item["from"], item["to"] - item["from"] + 1
    )
    return "\n".join(got["lines"])


async def _load_cited(folders, result: str, items: list[dict]) -> None:
    """The text of the file parts a result quotes, for the quote check."""
    known = {i["id"]: i for i in items}
    cited = []
    for q in quotes(result):
        m = re.match(r"(?i)\s*(F\d+)", q["place"])
        item = known.get(m.group(1).upper()) if m else None
        if item is not None:
            cited.append(item)
    await _load(folders, cited)


async def _load(folders, parts: list[dict]) -> None:
    for item in parts:
        if item.get("picture"):
            item["text"] = ""  # no lines: a quote of a picture cannot be confirmed
        if "text" not in item:
            try:
                item["text"] = await file_text(folders, item)
            except ToolError:
                item["text"] = ""  # gone or revoked: its quotes cannot be confirmed


# ---- the run -------------------------------------------------------------------


def _material_text(parts: list[dict]) -> str:
    if not parts:
        return "There is no material beyond the goal: use the goal, the notes and your tools."
    return f"Your material: read each part with {READ}:\n" + listing(parts)


async def work(runner, task: dict) -> None:
    """Run a General task (`runner` is the TaskRunner)."""
    from prophet import skills
    from prophet.tasks import NO_TASKS, TaskError, _cut

    lim = task["limits"]
    goal = task["goal"]
    items = inventory(goal)
    left: list[str] = []
    if task.get("files"):
        found, left = await file_items(runner.folders, task["files"])
        if not found and left:
            raise TaskError("the files given have no text to read: " + "; ".join(left))
        items += found
    async with runner.db.connection() as conn:
        await conn.execute(
            "UPDATE tasks SET inventory = %s WHERE id = %s",
            (json_text(items, ensure_ascii=False), task["id"]),
        )
    task["inventory"] = items
    check_model = await runner.runner.model_for("check", task["project_id"])
    budget = step_budget(await runner.runner.llm.context_size(check_model))
    need = needed_steps(items, budget)
    # Material too big for the steps is not refused yet: the plan may narrow it.
    too_big = need > lim["general_steps"]
    exclude = (*NO_TASKS, *await _sql_tools(runner, task["project_id"]))

    if not too_big and sum(i["chars"] for i in items) <= budget:
        # Short path: everything fits one step, so there is nothing to split or combine.
        prompt = SHORT.format(goal=head(goal), material=_material_text(items))
        result = await _read_step(
            runner, task, 1, "Read and answer", prompt, [i["id"] for i in items], [], exclude
        )
        problems = await _quote_check(runner, task, result, items)
        if problems:
            result = await _read_step(
                runner,
                task,
                1,
                "Read and answer",
                prompt
                + REDO.format(problems=_listed(problems), earlier=_cut(result, 4000), read=READ),
                [i["id"] for i in items],
                [],
                exclude,
            )
            problems = await _quote_check(runner, task, result, items)
        found = _audit(problems, items, await _read_parts(runner, task), {})
        report = await runner._step(
            task,
            "report",
            "Report",
            SHORT_REPORT.format(goal=head(goal), answer=_cut(result, 8000), audit=found),
            position=2,
            use_tools=False,
        )
        # Numbers are checked in the writer's text only: code's own notes below
        # (line ranges, characters a line) are not claims.
        unbacked = await runner._unbacked(task, report, [result])
        report += _code_notes(problems, items, await _read_parts(runner, task), {})
        report += _left_note(left)
        report += unbacked
        await runner._end(task["id"], "done", report=report)
        return

    async with runner.db.connection() as conn:
        listed = await skills.catalog(conn, task["project_id"])
    skill_lines = (
        PLAN_SKILLS.format(
            lines="\n".join(f"- {s['name']}: {s['summary']}" for s in listed),
            most=skills.BRANCHES_MAX,
        )
        if listed
        else ""
    )
    max_steps = lim["general_steps"]
    from prophet import each

    files = each.eligible(items)  # many files: the plan may read each by a form

    def plan_problem(status: str, answer: str | None, may_search: bool) -> str | None:
        if stub(answer):
            return "no answer"
        try:
            if may_search and files and each.parse_each(answer):
                return None
            if may_search and parse_search(answer):
                return None
            if too_big:
                return (
                    "the material is too big to read whole: answer with "
                    + ('{"each": "what one row describes"} or ' if may_search and files else "")
                    + 'a search, {"search": ["word or phrase"]}'
                )

            parse_plan(answer, items, budget, max_steps)
        except PlanError as exc:
            return str(exc)
        return None

    def plan_prompt(may_search: bool) -> str:
        search = (
            PLAN_SEARCH.format(
                most=SEARCH_TEXTS,
                must=SEARCH_MUST.format(max_steps=max_steps) if too_big and not files else "",
            )
            if may_search
            else ""
        )
        if may_search and files:
            search += each.PLAN_EACH.format(
                files=len(files),
                must=each.EACH_MUST.format(max_steps=max_steps) if too_big else "",
            )
        return PLAN.format(
            goal=each.goal_text(goal) if may_search and files else head(goal),
            inventory=listing(items),
            budget=budget,
            max_steps=max_steps,
            search=search,
            skills=skill_lines,
        )

    finish = FINISH_PLAN.replace("{budget}", str(budget)).replace("{max_steps}", str(max_steps))
    answer = await runner._step(
        task,
        "plan",
        "Plan",
        plan_prompt(True),
        use_tools=False,
        problem=lambda status, answer: plan_problem(status, answer, True),
        finish=finish,
    )
    about = each.parse_each(answer) if files else None
    if about:
        await each.work(runner, task, files, about, left)
        return
    searched = ""
    try:
        texts = parse_search(answer)
    except PlanError:
        texts = None
    if texts:
        # The planner narrowed the material: code searches it, keeps the parts
        # with a line found and asks for the plan again over those.
        said = ", ".join(json.dumps(t, ensure_ascii=False) for t in texts)
        hits, why = await search_items(runner.folders, task.get("files"), items, texts)
        if hits is None or not hits:
            why = why or "nothing was found"
            if too_big:
                raise TaskError(
                    f"the search for {said} cannot narrow the material: {why}. "
                    + _too_big(items, need, lim["general_steps"])
                )
            searched = f"The plan searched for {said}: {why}, so all of the material is read."
        else:
            out = [i for i in items if i["id"] not in hits]
            items = [{**i, "hits": hits[i["id"]]} for i in items if i["id"] in hits]
            need = needed_steps(items, budget)
            if need > max_steps:
                raise TaskError(
                    f"the search for {said} kept {len(items)} parts, still too many: "
                    + _too_big(items, need, max_steps)
                )
            too_big = False
            searched = f"The plan searched for {said} and kept {len(items)} parts with a line found"
            if out:
                names = ", ".join(i["name"] for i in out[:20])
                more = f" and {len(out) - 20} more" if len(out) > 20 else ""
                searched += f"; left out {len(out)} parts with none: {names}{more}"
            searched += "."
        answer = await runner._step(
            task,
            "plan",
            "Plan",
            plan_prompt(False),
            use_tools=False,
            problem=lambda status, answer: plan_problem(status, answer, False),
            finish=finish,
        )
    elif too_big:
        raise TaskError(
            _too_big(items, need, max_steps) + "; the plan did not narrow it with a search"
        )
    try:
        plan = parse_plan(answer, items, budget, max_steps)
        note = ""
    except PlanError as exc:
        plan = split_plan(_loose(answer, items), items, budget)
        note = f"The planner's plan was refused ({exc}); code split the material by size."
    steps = plan["steps"]
    async with runner.db.connection() as conn:
        for n, s in enumerate(steps, start=1):
            await conn.execute(
                "INSERT INTO task_steps (task_id, position, kind, title, instructions, status,"
                " material) VALUES (%s, %s, 'check', %s, %s, 'pending', %s)"
                " ON CONFLICT (task_id, position) DO NOTHING",  # a resumed task has them
                (task["id"], n, s["title"], s["instructions"], json_text(s["material"])),
            )
    known = {i["id"]: i for i in items}
    results = await _run_steps(runner, task, steps, known, exclude)
    found_quotes = {n: p for n, (_, p) in results.items() if p}
    texts = [
        f"Step {n}. {steps[n - 1]['title']}\n{_cut(r, lim['result_chars'])}"
        for n, (r, _) in sorted(results.items())
    ]
    read = await _read_parts(runner, task)
    problems = [
        p for n in sorted(found_quotes) for p in (f"step {n}: {x}" for x in found_quotes[n])
    ]
    audit = _audit(problems, items, read, plan["skip"])
    if searched:
        audit += f"\n- {searched}"
    if note:
        audit += f"\n- {note}"
    position = len(steps) + 1
    combined, position = await _combine(runner, task, texts, position)
    joined = "\n\n".join(await runner._fitted(texts, task["project_id"], ("review", "report")))
    review = await runner._step(
        task,
        "review",
        "Review",
        REVIEW.format(goal=head(goal), results=joined, combined=combined, audit=audit, read=READ),
        position=position,
        only=(READ, "compute", "read_skill"),
        also=(READ,),
        instructions=f"Checks done in code:\n{audit}",
    )
    reviewed = (
        "(The review failed: it gave no answer. Say in the report that there was no review.)"
        if stub(review)
        else _cut(review, await runner._answer_room(task["project_id"], ("report",)))
    )
    report = await runner._step(
        task,
        "report",
        "Report",
        REPORT.format(
            goal=head(goal),
            answer=f"The combined answer:\n{combined}",
            review=reviewed,
            audit=audit,
        ),
        position=position + 1,
        use_tools=False,
    )
    unbacked = await runner._unbacked(task, report, [*texts, combined, review or ""])
    report += _code_notes(problems, items, read, plan["skip"])
    if searched:
        report += f"\n\n---\n{searched}"
    report += _left_note(left)
    report += unbacked
    await runner._end(task["id"], "done", report=report)


def _too_big(items: list[dict], need: int, most: int) -> str:
    total = sum(i["chars"] for i in items)
    return (
        f"the material ({total} characters) needs about {need} steps, and a General plan "
        f"may have at most {most}: raise the limit in Settings → Limits "
        "or give a smaller part of the material"
    )


def _loose(answer: str | None, items: list[dict]) -> dict | None:
    """The usable steps of a refused plan, for code's own split."""
    from prophet.tasks import loose_json

    data = loose_json(answer or "")
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        return None
    known = {i["id"] for i in items}
    steps = []
    for s in data["steps"]:
        if isinstance(s, dict) and str(s.get("title") or "").strip():
            material = s.get("material") or []
            material = [material] if isinstance(material, str) else material
            steps.append(
                {
                    "title": str(s["title"]).strip()[:200],
                    "instructions": str(s.get("instructions") or "").strip()[:2000],
                    "material": [str(m).upper() for m in material if str(m).upper() in known],
                    "skills": [],
                }
            )
    return {"steps": steps}


def _listed(problems: list[str]) -> str:
    return "\n".join(f"- {p}" for p in problems)


async def _sql_tools(runner, project_id: int | None) -> tuple[str, ...]:
    """The tools a General step does not get: queries to data sources and their kin."""
    tools = await runner.runner._tools(project_id)
    names = [name for name, t in tools.items() if t.source]
    return (*names, "get_query", "analyze", "search_past", "search_memory")


async def _read_step(
    runner, task, n, title, prompt, material, domains, exclude, *, kind="check"
) -> str:
    """One step that reads material; its parts are fixed before its run starts."""
    async with runner.db.connection() as conn:
        await conn.execute(
            "INSERT INTO task_steps (task_id, position, kind, title, status, material)"
            " VALUES (%s, %s, %s, %s, 'pending', %s)"
            " ON CONFLICT (task_id, position) DO UPDATE SET material = EXCLUDED.material",
            (task["id"], n, kind, title, json_text(material)),
        )
    return await runner._step(
        task,
        kind,
        title,
        prompt,
        position=n,
        domains=domains,
        exclude=exclude,
        also=(READ,),
    )


async def _tool_text(runner, task) -> list[str]:
    """What the task's node tools returned: a quote from there holds too."""
    async with runner.db.connection() as conn:
        rows = await (
            await conn.execute(
                "SELECT s.output::text AS out FROM trace_spans s JOIN runs r ON r.id = s.run_id"
                " WHERE r.conversation_id = %s AND s.kind = 'tool' AND s.output IS NOT NULL"
                " AND s.name <> %s",
                (task["conversation_id"], READ),
            )
        ).fetchall()
    return [r["out"] for r in rows]


async def _quote_check(runner, task, result: str, items: list[dict]) -> list[str]:
    if stub(result):
        return []
    await _load_cited(runner.folders, result, items)
    seen = await _tool_text(runner, task)
    problems = check_quotes(result, items, task["goal"], seen)
    unloaded = [i for i in items if "file" in i and "text" not in i]
    if problems and unloaded:
        # A quote may name no part, or the wrong one: look in every file part
        # the task has read before calling it made up (each is loaded once).
        read = await _read_parts(runner, task)
        await _load(runner.folders, [i for i in unloaded if i["id"] in read])
        problems = check_quotes(result, items, task["goal"], seen)
    return problems


def stub(answer):
    from prophet.tasks import stub as _stub

    return _stub(answer)


async def _read_parts(runner, task) -> set[str]:
    """The parts some run of the task read successfully (from the trace)."""
    async with runner.db.connection() as conn:
        rows = await (
            await conn.execute(
                "SELECT DISTINCT upper(s.input->'arguments'->>'part') AS part FROM trace_spans s"
                " JOIN runs r ON r.id = s.run_id WHERE r.conversation_id = %s"
                " AND s.kind = 'tool' AND s.name = %s AND s.error IS NULL",
                (task["conversation_id"], READ),
            )
        ).fetchall()
    return {r["part"] for r in rows if r["part"]}


def _audit(problems: list[str], items: list[dict], read: set[str], skip: dict) -> str:
    lines = [f"- quote struck: {p}" for p in problems]
    unread = [i for i in items if i["id"] not in read and i["id"] not in skip]
    if unread:
        lines.append("- not looked at: " + ", ".join(f"{i['id']} ({i['name']})" for i in unread))
    for part, why in skip.items():
        lines.append(f"- skipped by the plan: {part}: {why}")
    return "\n".join(lines) or "- nothing found"


def _left_note(left: list[str]) -> str:
    """Files code could not give to any step (binary, too big, too many)."""
    if not left:
        return ""
    shown = "; ".join(left[:20]) + (f"; and {len(left) - 20} more" if len(left) > 20 else "")
    return f"\n\n---\nNot read, not text, too big or machine-made: {shown}."


def _code_notes(problems: list[str], items: list[dict], read: set[str], skip: dict) -> str:
    """What code adds under the report: struck quotes and material nobody read."""
    out = []
    if problems:
        shown = problems[:NOTES_SHOWN]
        more = len(problems) - len(shown)
        out.append(
            "Checked in code: these quotes are not in the material word for word, or not "
            "at the place given, so the claims on them are not proven:\n"
            + _listed(shown)
            + (f"\n…and {more} more, listed under the steps of the task." if more > 0 else "")
        )
    unread = [i for i in items if i["id"] not in read and i["id"] not in skip]
    if unread:
        out.append(
            "Not looked at: "
            + ", ".join(f"{i['id']} ({i['name']})" for i in unread)
            + ". No step read these parts."
        )
    if skip:
        out.append(
            "Skipped by the plan: " + "; ".join(f"{p}: {why}" for p, why in skip.items()) + "."
        )
    return ("\n\n---\n" + "\n\n".join(out)) if out else ""


async def _run_steps(runner, task, steps, known, exclude) -> dict[int, tuple[str, list[str]]]:
    """The steps side by side, as many at once as the model's slots allow; each
    result's quotes are checked, and a step with a bad quote is done once more."""
    from prophet.tasks import CHECKS_PER_SLOT, _cut

    lim = task["limits"]
    model = await runner.runner.model_for("check", task["project_id"])
    slots = await runner.runner.llm.capacity(model)
    gate = asyncio.Semaphore(max(1, min(lim["parallel_checks"], CHECKS_PER_SLOT * slots)))
    items = list(known.values())

    async def one(n: int, step: dict) -> tuple[int, tuple[str, list[str]]]:
        async with gate:
            parts = [known[m] for m in step["material"]]
            prompt = STEP.format(
                goal=head(task["goal"]),
                n=n,
                total=len(steps),
                title=step["title"],
                instructions=step["instructions"] or step["title"],
                material=_material_text(parts),
                read=READ,
            )
            result = await _read_step(
                runner, task, n, step["title"], prompt, step["material"], step["skills"], exclude
            )
            problems = await _quote_check(runner, task, result, items)
            if problems and not stub(result):
                listed = _listed(problems)
                again = await _read_step(
                    runner,
                    task,
                    n,
                    step["title"],
                    prompt + REDO.format(problems=listed, earlier=_cut(result, 4000), read=READ),
                    step["material"],
                    step["skills"],
                    exclude,
                )
                if not stub(again):
                    result = again
                    problems = await _quote_check(runner, task, result, items)
                    note = f"Done again after code found quotes not in the material:\n{listed}" + (
                        f"\n\nStill not in the material:\n{_listed(problems)}" if problems else ""
                    )
                    result += "\n\n---\n" + note
                    await runner._set_step(task["id"], n, "done", result)
            return n, (result, problems)

    jobs = [asyncio.create_task(one(n, s)) for n, s in enumerate(steps, start=1)]
    try:
        return dict(await asyncio.gather(*jobs))
    finally:
        for job in jobs:
            job.cancel()


async def _combine(runner, task, texts: list[str], position: int) -> tuple[str, int]:
    """One combined answer: in one step when the results fit, else by groups
    that fit and then their combinations, up to MAX_LEVELS."""
    from prophet.tasks import _cut

    model_ctx = await runner.runner.llm.context_size(
        await runner.runner.model_for("combine", task["project_id"])
    )
    room = int(context.budget(model_ctx) * 0.6)
    level = texts
    for depth in range(1, MAX_LEVELS + 1):
        groups = batches(level, room) if sum(len(t) + 2 for t in level) > room else [level]
        if len(groups) == 1 or depth == MAX_LEVELS:
            parts = groups[0] if len(groups) == 1 else level
            if len(groups) > 1:  # still too much at the last level: cut to fit
                parts = await runner._fitted(level, task["project_id"], ("combine",))
            combined = await runner._step(
                task,
                "combine",
                "Combine",
                COMBINE.format(goal=head(task["goal"]), part="", results="\n\n".join(parts)),
                position=position,
                only=("compute", "read_skill"),
            )
            position += 1
            if stub(combined):
                combined = "(Combining failed: it gave no answer. Work from the steps' results.)"
            keep = await runner._answer_room(task["project_id"], ("review", "report"))
            return _cut(combined, keep), position
        nxt = []
        for g, group in enumerate(groups, start=1):
            part = await runner._step(
                task,
                "combine",
                f"Combine, level {depth}, group {g} of {len(groups)}",
                COMBINE.format(
                    goal=head(task["goal"]),
                    part=f" (group {g} of {len(groups)}; the other groups are combined apart)",
                    results="\n\n".join(group),
                ),
                position=position,
                only=("compute", "read_skill"),
            )
            position += 1
            nxt.append(
                f"Group {g} of level {depth}\n"
                + ("(no answer)" if stub(part) else _cut(part, max(2000, room // len(groups))))
            )
        level = nxt
    raise AssertionError("unreachable")


# ---- choosing the kind -------------------------------------------------------------

NUMERIC = re.compile(
    r"(\d{1,2}[./-]\d{1,2}|\d+\s*%|\b(19|20)\d{2}\b|\bQ[1-4]\b"
    r"|how (many|much|often)|\bshare\b|\brate\b|\bcount\b|\baverage\b|\bmean\b|\bmedian\b"
    r"|\btrend|\bper (day|week|month|hour)|\bby (day|week|month|hour)|\bdaily\b|\bweekly\b"
    r"|\bmonthly\b|\brevenue\b|\bsales\b|\bvolume\b|\bgrowth\b|\bdecline\b|\bearly sign"
    r"|сколько|дол[яиюей]\b|процент|средн|медиан|динамик|тренд|рост|паден|выручк|продаж"
    r"|по дням|по неделям|по месяцам|по часам|за (день|неделю|месяц|квартал|год|период)"
    r"|в день|в неделю|в месяц|ранн(ий|ие|его) (признак|сигнал)|объ[её]м|колич)",
    re.IGNORECASE,
)

KINDS = ("analysis", "general", "swarm", "development")

# What Settings → Task kinds shows; the Auto rule is `choose` below.
ABOUT = [
    {
        "kind": "analysis",
        "name": "Analysis",
        "for": "Questions about numbers and periods, answered from the data sources with SQL.",
        "steps": "plan of checks → checks with saved queries and the step judge → combine "
        "→ review → report",
        "accepted": "every number comes from a saved query; code re-checks the numbers, the "
        "step judge may send a check back",
    },
    {
        "kind": "general",
        "name": "General",
        "for": "Work over texts, notes and files: read, compare, sum up, write.",
        "steps": "material in parts → plan by meaning → steps that read only their parts "
        "→ combine → review → report",
        "accepted": "code checks every quote word for word in its part (one redo), sizes "
        "the steps to the model's context and lists what was not looked at",
    },
    {
        "kind": "swarm",
        "name": "Swarm",
        "for": "A hard question from the data sources, given to many agents at once (Settings → "
        "Limits: agents, critique rounds). Only when you ask for it; Auto never chooses it.",
        "steps": "angles → agents work alone, side by side → board of their claims → "
        "critique: each checks two others' cards → combine → review → report",
        "accepted": "as Analysis: saved queries and the step judge on every agent; code "
        "reads the cards and counts the votes, the review re-checks the best-supported",
    },
]
ABOUT.append(
    {
        "kind": "development",
        "name": "Development",
        "for": "A script or a change to code in one folder granted for writing: build it, "
        "run it, fix it. Only when you ask for it; Auto never chooses it. Its models: "
        "Settings → Models, Development roles.",
        "steps": "plan of steps, each with a check command → steps one by one, writing and "
        "running code → the code runs each check (a failed one is redone) → test of the "
        "whole work → review → report",
        "accepted": "a step is done when its check command exits 0, run by the code "
        "read-only; the report carries every check's output as it was",
    }
)
AUTO = (
    "Analysis when the project has data sources and the goal asks about numbers or "
    f"periods; General otherwise, and always for a goal over {GOAL_INLINE} characters."
)


# "задачу Development", "a Development task", "kind development": the owner names
# the kind in words (task #117 came from "As task" and ran as General).
NAMED_DEVELOPMENT = re.compile(
    r"(?:\btask|задач\w*)\s+(?:kind\s+|типа\s+)?development\b|\bdevelopment\s+(?:task|задач)",
    re.IGNORECASE,
)


def choose(goal: str, has_sources: bool) -> tuple[str, str]:
    """Auto: the kind of a task and why, decided by code, never by a model.

    Analysis when the project can query a data source and the goal asks about
    numbers or periods; General otherwise.
    """
    if len(goal) > GOAL_INLINE:
        return "general", "the goal carries its own material"
    if not has_sources:
        return "general", "no data sources in this project"
    if NUMERIC.search(goal):
        return "analysis", "data sources and a question about numbers or periods"
    return "general", "the goal is not about numbers or periods"
