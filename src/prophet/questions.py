"""Prophet asks the owner, and suggests facts for the owner's notes.

`ask_owner` is handled by the agent runner itself: the run waits until the
owner answers, and the answer goes back to the model as the tool's result.
`propose_note` only stores a proposal; the notes change when the owner
accepts it. Neither lets model output act on its own.
"""

import re

from psycopg.types.json import Jsonb

from prophet import projects
from prophet.tools import Tool, ToolError

ASK_OWNER = "ask_owner"
QUESTION_CHARS = 1000
OPTIONS = 6  # at most this many offered answers
OPTION_CHARS = 200
NOTE_CHARS = 1000

NO_ANSWER = (
    "The owner is not available now. Choose a reasonable assumption, state it plainly in "
    "your result and put the question in the list of questions for the owner."
)


async def _never(args: dict, ctx) -> dict:  # the runner handles ask_owner itself
    raise ToolError("ask_owner is handled by Prophet itself")


ASK = Tool(
    ASK_OWNER,
    "Ask the owner and wait for the answer. Only when a conclusion depends on knowledge "
    "that is neither in the data nor in the notes: what an owner's term means, how a "
    "process works, which definition the owner wants, or when the numbers contradict your "
    "explanation. One short, concrete question. If the answer is one of a few choices, "
    "give them in `options` (2 to 6 short answers) instead of listing them in the question: "
    "the owner taps one, or writes their own answer. "
    "Do not ask what a query can find out. Ask in the owner's language.",
    {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "the question for the owner"},
            "options": {
                "type": "array",
                "items": {"type": "string"},
                "description": "optional: 2 to 6 short answers the owner can pick from",
            },
        },
        "required": ["question"],
    },
    _never,
)


def check_question(args: dict) -> str:
    question = args["question"].strip()
    if not question:
        raise ToolError("the question is empty")
    if len(question) > QUESTION_CHARS:
        raise ToolError(f"the question is longer than {QUESTION_CHARS} characters: shorten it")
    return question


def check_options(args: dict) -> list[str]:
    """The answers offered with a question: none, or 2 to OPTIONS distinct short ones."""
    raw = args.get("options") or []
    options = []
    for option in raw:
        text = " ".join(str(option).split())
        if text and text not in options:
            options.append(text)
    if len(options) == 1:
        raise ToolError("give at least two options, or none")
    if len(options) > OPTIONS:
        raise ToolError(f"more than {OPTIONS} options: keep the main ones")
    for text in options:
        if len(text) > OPTION_CHARS:
            raise ToolError(f"an option is longer than {OPTION_CHARS} characters: shorten it")
    return options


def picked(options: list[str], answer: str) -> str:
    """An answer that is only an option's number ("2", "2.") means that option."""
    match = re.fullmatch(r"\s*(\d{1,2})\s*[.)]?\s*", answer)
    if options and match and 1 <= int(match.group(1)) <= len(options):
        return options[int(match.group(1)) - 1]
    return answer


def with_options(question: str, options: list[str]) -> str:
    """The question as text, its options numbered under it (the chat, Telegram)."""
    if not options:
        return question
    return question + "\n" + "\n".join(f"{i}. {o}" for i, o in enumerate(options, 1))


async def _propose_note(args: dict, ctx) -> dict:
    text = args["text"].strip()
    if not text:
        raise ToolError("the text is empty")
    if len(text) > NOTE_CHARS:
        raise ToolError(f"the note is longer than {NOTE_CHARS} characters: shorten it")
    async with ctx.db.connection() as conn:
        if args.get("project"):
            project_id = (await projects.by_name(conn, args["project"]))["id"]
        else:  # the run's own project; none means the general notes
            run = await (
                await conn.execute("SELECT project_id FROM runs WHERE id = %s", (ctx.run_id,))
            ).fetchone()
            project_id = run["project_id"] if run else None
        row = await (
            await conn.execute(
                "INSERT INTO note_proposals (run_id, text, status, project_id)"
                " VALUES (%s, %s, 'proposed', %s) RETURNING id",
                (ctx.run_id, text, project_id),
            )
        ).fetchone()
    return {
        "proposal_id": row["id"],
        "note": "proposal saved; it goes into the memory only if the owner accepts it",
    }


PROPOSE_NOTE = Tool(
    "propose_note",
    "Propose adding a fact to the project's memory (or to the general notes), so it holds "
    "in every later task. Only a fact the owner confirmed or that queries firmly "
    "established (with the query number); one or two sentences, in the owner's language. "
    "Only the owner changes the memory.",
    {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "the fact"},
            "project": {
                "type": "string",
                "description": "project name; default: this run's project or the general notes",
            },
        },
        "required": ["text"],
    },
    _propose_note,
)


async def decide_proposal(db, proposal_id: int, accept: bool) -> str | None:
    """Accept (append to the memory) or reject a proposal. None if there is none to decide.

    A proposal for a project goes into that project's memory, one without a
    project into the general notes. Raises ValueError if they would grow
    past their limit.
    """
    from prophet.agent import NOTES_LIMIT  # the agent imports this module

    async with db.connection() as conn:
        async with conn.transaction():
            row = await (
                await conn.execute(
                    "SELECT text, project_id FROM note_proposals"
                    " WHERE id = %s AND status = 'proposed' FOR UPDATE",
                    (proposal_id,),
                )
            ).fetchone()
            if row is None:
                return None
            if accept and row["project_id"] is not None:
                project = await (
                    await conn.execute(
                        "SELECT notes FROM projects WHERE id = %s FOR UPDATE", (row["project_id"],)
                    )
                ).fetchone()
                new = (project["notes"].rstrip() + "\n" + row["text"]).strip()
                if len(new) > projects.NOTES_LIMIT:
                    limit = projects.NOTES_LIMIT
                    raise ValueError(f"the project memory would be longer than {limit} characters")
                await conn.execute(
                    "UPDATE projects SET notes = %s, updated_at = now() WHERE id = %s",
                    (new, row["project_id"]),
                )
            elif accept:
                notes = await (
                    await conn.execute("SELECT value FROM settings WHERE key = 'notes' FOR UPDATE")
                ).fetchone()
                old = notes["value"] if notes and isinstance(notes["value"], str) else ""
                new = (old.rstrip() + "\n" + row["text"]).strip()
                if len(new) > NOTES_LIMIT:
                    raise ValueError(f"the notes would be longer than {NOTES_LIMIT} characters")
                await conn.execute(
                    "INSERT INTO settings (key, value) VALUES ('notes', %s)"
                    " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
                    (Jsonb(new),),
                )
            status = "accepted" if accept else "rejected"
            await conn.execute(
                "UPDATE note_proposals SET status = %s, decided_at = now() WHERE id = %s",
                (status, proposal_id),
            )
    return status
