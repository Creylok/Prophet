"""What the owner has not seen yet: new answers in chats, finished tasks, goal news,
skills added since.

A chat keeps the last message the owner saw in it; the assistant's messages
after it are unread. Seeing a chat also counts as seeing the tasks whose
results it showed. A task is new when it finished after the owner last
opened it; a goal, when a hypothesis was decided or the goal closed after that;
a skill, until the owner first opens it. A plugin's new version asks for
attention (the dot by Settings) until the owner approves it or puts it off.
"""

from prophet import needs, plugins
from prophet.agent import MAIN_CONVERSATION


async def summary(conn) -> dict:
    """Unread answers per chat (0 is the general chat), and the new tasks and goals."""
    chats = await (
        await conn.execute(
            "SELECT coalesce(p.id, 0) AS project, count(*) AS n FROM messages m"
            " LEFT JOIN chat_seen s ON s.conversation_id = m.conversation_id"
            " LEFT JOIN projects p ON p.conversation_id = m.conversation_id"
            " WHERE m.role = 'assistant' AND m.channel <> 'stage'"
            " AND m.id > coalesce(s.message_id, 0)"
            " AND (p.id IS NOT NULL OR m.conversation_id = %s)"
            " GROUP BY coalesce(p.id, 0)",
            (MAIN_CONVERSATION,),
        )
    ).fetchall()
    tasks = await (
        await conn.execute(
            "SELECT id FROM tasks WHERE finished_at IS NOT NULL"
            " AND finished_at > coalesce(seen_at, '-infinity') ORDER BY id"
        )
    ).fetchall()
    goals = await (
        await conn.execute(
            "SELECT g.id FROM goals g WHERE greatest(g.closed_at,"
            " (SELECT max(h.decided_at) FROM hypotheses h WHERE h.goal_id = g.id))"
            " > coalesce(g.seen_at, '-infinity') ORDER BY g.id"
        )
    ).fetchall()
    new_skills = await (
        await conn.execute("SELECT id FROM skills WHERE seen_at IS NULL ORDER BY id")
    ).fetchall()
    return {
        "chats": {str(r["project"]): r["n"] for r in chats},
        "tasks": [r["id"] for r in tasks],
        "goals": [r["id"] for r in goals],
        "skills": [r["id"] for r in new_skills],
        "plugins": await plugins.waiting(conn),
        "needs": len(await needs.items(conn)),  # the "Needs you" list on Live
    }


async def see_chat(conn, conversation_id: int, message_id: int) -> None:
    """The owner saw this chat up to this message, and the task results in it."""
    await conn.execute(
        "INSERT INTO chat_seen (conversation_id, message_id) VALUES (%s, %s)"
        " ON CONFLICT (conversation_id) DO UPDATE"
        " SET message_id = greatest(chat_seen.message_id, excluded.message_id)",
        (conversation_id, message_id),
    )
    await conn.execute(
        "UPDATE tasks SET seen_at = now() WHERE finished_at IS NOT NULL AND id IN"
        " (SELECT task_id FROM messages WHERE conversation_id = %s AND id <= %s"
        "  AND task_id IS NOT NULL AND role = 'assistant' AND channel <> 'task')",
        (conversation_id, message_id),
    )


async def see(conn, table: str, item_id: int) -> bool:
    """The owner opened this task, goal or skill."""
    query = {
        "tasks": "UPDATE tasks SET seen_at = now() WHERE id = %s",
        "goals": "UPDATE goals SET seen_at = now() WHERE id = %s",
        "skills": "UPDATE skills SET seen_at = coalesce(seen_at, now()) WHERE id = %s",
    }[table]
    cur = await conn.execute(query, (item_id,))
    return cur.rowcount == 1


async def see_all_skills(conn) -> None:
    """The owner marked every new skill as seen."""
    await conn.execute("UPDATE skills SET seen_at = now() WHERE seen_at IS NULL")
