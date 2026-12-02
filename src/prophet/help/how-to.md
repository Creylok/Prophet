# How to do things in Omniscient

Short steps for common things. The menu on the left has: Prophet (the main chat), Live, Projects, Tasks, Goals, Agents, Memory, Skills, Queries, Sources, Traces, Nodes, Models, Settings.

## Create a project

**Projects** → **New project**: a name and a description. A project has its own chat, memory (project notes), tasks, skills and sources. In the main chat you can also start work in a project: "in Website: …".

## Start a task

**Tasks** → **New task**: the goal, the project and the kind (Analysis for data and SQL, General for files and text, or Auto). Or write the goal in a chat and press **As task** next to Send. A task plans, checks, reviews and writes a report; you can stop it, and it may ask you questions.

## Set a goal

**Goals** → **New goal**: a goal with a data passport and hypotheses that Prophet checks over time.

## Create a custom agent

**Agents** → **New agent**, then its tools, **Add stages**, **Run now**, Shadow → Live. Or **Templates** → **Use** on one (a morning summary, a mail digest, watching a page…), change the words, and Prophet drafts it on a card. Or just ask in a chat. See the help page "Agents".

## Add an MCP server to a machine

**Nodes** → **Add MCP server** at the machine: pick Web, Mail or Telegram, fill in its settings and press Add. The node restarts with it; then allow its tools. Secrets go only to the node.

## Fix a task that goes the wrong way

On the task's page, **Correct the course**: write what to change ("count only November"). The steps that start next follow it. A finished task has **Run again** and **Change and run**.

## Say an answer or a report is wrong

Press the thumb down under it and say what is wrong. On a task's report, then press **Suggest a skill fix**: Prophet proposes one change to a skill the task followed, and you **Accept** or **Reject** it.

## See where an answer came from

Press **Sources** next to the thumbs under the answer: the facts, messages, files, queries and pages it drew on. A quote it could not find is named there in amber.

## Start a new topic, or ask again

**New topic** above the chat field: Prophet forgets the chat above the line for the next questions. **Retry** under the last answer asks the same question again.

## Keep paid models in check

**Models** → each server's **Prices** (Claude's are known), the **Paid models** panel shows the spend. **Settings** → **Limits** → the monthly limit. A second model per role (**If it has no server**) answers when the first one has no server.

## Connect a machine (a node)

**Nodes** → **Connect a machine**, give it a name, then run the shown `curl … | sh -s -- <code>` on that machine. Allow its tools on the Nodes page.

## Give Prophet internet access (web search, reading pages)

On a node: run SearXNG in Docker, then **Nodes** → **Add MCP server** at the machine → Web, with the SearXNG address, and Add. Then enable `web_search` and `web_read` on **Nodes** and mark them Reads. Full steps: the help page "Internet access and ready-made MCP servers".

## Let Prophet read or write files on a machine

Ask in a chat ("read ~/Work/notes on mac"); Prophet asks for the folder on a card, you Allow or Deny. Granted folders are on the **Nodes** page with **Read only** and **Revoke**.

## Put a folder into memory

**Nodes** → the granted folder → choose **Memory: everywhere** or **Memory: <project>**. Its text files are read into memory and found by search_memory.

## Keep a fact, or let Prophet propose facts

Say it in a chat: "remember that invoices go out on the 1st" ("forget fact #12" deletes one). Or **Memory** → Add a fact (Everywhere or a project). The **Memory** switch there (on by default) has Prophet pick facts out of new answers and reports; confirm, edit or reject them under Proposed, or switch on **Auto memory** to confirm them as they come.

## Get reminded of something on a day

Say it in a chat: "remind me tomorrow at 10 to call Anna" ("напомни…"). Or **Memory** → Add a fact, for example "Send the report to Anna", and set **Remind on** (and a time if you want it at that minute). On that day Prophet writes to you in Telegram (if it is set up) and the fact waits under Reminders on the Memory page until you press Done. A fact that stops holding on a day gets **Holds until**: after it, search no longer finds the fact.

## Add a model server or choose models

**Models** → **Add model server** (Ollama, OpenAI-compatible or the Anthropic API). **Settings** → models: the default model, a model per role, and the Embeddings model for memory.

## Add a data source (SQL)

**Sources** → **Add source**: ClickHouse, PostgreSQL, MS SQL Server or a folder of files (CSV, Excel, Parquet, JSON) through a node, then bind it to projects. A folder must be granted for reading first: ask Prophet in a chat to read it.

## Add or import a skill

**Skills** → **New skill**, or **Import files** (drop folders with SKILL.md). A skill is text the model is told for a role; it never changes what the model may do.

## See what happened

**Traces**: every run, each model call and tool call. **Live**: what runs now, and at the top **Needs you**: questions, approvals and command or folder cards waiting for you, failed agent cases, interrupted tasks, memory contradictions and plugin versions to approve (the number by Live in the menu). Click a row to go where it is dealt with. **Queries**: saved SQL with results.

## Clients, keys, Telegram, limits, notes

**Settings**: notes (your global memory), limits, your time zone, clients and their keys (/api/v1 and /mcp), plugins, GitHub tokens, Telegram.
