# What Prophet can do

A short map of Prophet's abilities, for questions like "could you do this?". Each line points to the help page with the details.

## Remember

- **Notes** (Settings) and each **project's memory** go whole into every run, up to 4000 characters each. This is only the part that is always in the prompt.
- **Long-term memory** has no such limit: earlier chat answers, finished tasks' reports, what agents found, facts, things and links, files of folders put into memory, and this help. search_memory finds them by meaning (with the Embeddings model, Settings → Models) and by words. See "Memory".
- **Facts** on the Memory page: the owner adds them, or says "remember …" / "forget …" in a chat; the Memory role proposes them from every new chat answer, task report and agent result, and the owner confirms, edits or rejects each one (or switches on Auto memory). A fact may carry a day, and a time, to be reminded on ("remind me tomorrow at 10…"), in Telegram and on Needs you.
- **Files**: a folder on a node put into memory is read every 10 minutes, so whatever is written there (also by an agent) is found later. See "Nodes, tools and files".

## Show its work and learn from mistakes

- **Sources** under a chat answer: what the answer drew on, worked out by code from the tools' results, and quotes it could not find. See "Chats and projects".
- **👍/👎** under answers and reports keep your verdict with them. On a report marked 👎, **Suggest a skill fix** has the Lessons role propose one change to a skill the task followed; you accept it or not. See "Tasks and goals".
- **Correct the course** of a running task, and **Run again** or **Change and run** a finished one.
- Answers in Omniscient appear as the model writes them.

## Work on its own, again and again

An **agent** (Agents page) is the way to do the same work regularly: it works in stages with the node tools the owner allows it, by hand or on a **schedule** (every N minutes, daily, weekly or monthly). A schedule may first call a reading tool without the model and start the agent only when the answer is new, so it costs nothing while nothing happens. Ask in a chat ("do this every morning at 9") and Prophet drafts the agent on a card; the owner creates it. **Templates** on the Agents page give ready descriptions to start from. A stage can also run a whole task (plan, checks, review, report), so a weekly analysis is done with a task's checks. A **task** is one piece of work with a plan and a report, not a repeating one. See "Agents".

An agent's result is posted to its project's chat, and each done case (not in shadow mode) goes into long-term memory: what its stages found is found later by search_memory, and with fact proposals on the Memory role picks lasting facts out of it. So an agent that reads and sums up something every day builds up memory of it.

## Reach other services

Any service with an MCP server (mail, messengers, spreadsheets, company systems) becomes tools: add the server to a node (Nodes → **Add MCP server** for web, mail and Telegram, or by hand in the node's config), then enable its tools on the Nodes page. Every new tool is off until enabled. A tool that acts (sends, writes, changes) can be set per agent to **Ask me**, so each call waits for the owner's approval. Its secrets stay on the node. See "Nodes, tools and files".

**The internet**: web search and reading pages and PDFs come from the `web` server of prophet-mcp on a node (with SearXNG or the Brave Search API). Ready-made servers for mail and a Telegram bot in your channels are there too. How to set them up: "Internet access and ready-made MCP servers".

## Data and files

- SQL **sources** (ClickHouse, PostgreSQL, MS SQL Server, or a folder of CSV/Excel/Parquet files) through a node, with every query saved as evidence. See "Sources, skills and evidence".
- **Files** on nodes in folders the owner grants from a chat: read, search, and write in folders granted for writing. PDF, Word and Excel read as text; a scanned PDF page is looked at as a picture by a model that sees pictures. Shell commands run in the granted folder, in a sandbox, when the owner allows them on the machine.
- **Pictures**: attach them in the chat or send them to the Telegram bot; a model that sees pictures reads them.
- **Voice**: with a Speech to text model (Settings → Models), the microphone by the chat field and voice messages to the Telegram bot become the owner's words. See "Models".

## What it does not do

- It does not listen all the time: it works when the owner writes, when a task runs, or when an agent's schedule or another agent starts it. A schedule every few minutes is the nearest thing to watching.
- It never acts outside on its own unless the owner allowed that tool for that agent; nothing is enabled by itself. A chat's call to an acting tool always waits for the owner's card.
- It does not speak: answers come as text. It hears the owner only when a Speech to text model is chosen (Settings → Models); without one a voice message to the Telegram bot is saved as a file.
- It does not delete chat messages, tasks or queries; facts can be deleted ("forget fact #12" or on the Memory page).
