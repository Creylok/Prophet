# Agents

An agent is configuration, not code: a name over a project (its memory, skills and sources) and the node tools it may use.

## Create an agent (a custom agent)

1. Open **Agents** in the menu and press **New agent**.
2. Give it a **Name**, pick its **Project** (the agent knows what that project knows: its memory, skills and sources) and write **What it does**. Press **Create agent**. It starts in shadow mode.
3. On its card, under the tools of each node, set every tool it may use: a reading tool **Off** or **On**, an acting tool **Off**, **Ask me** (each call waits for your approval) or **On its own**. A tool must first be allowed on the **Nodes** page.
4. Press **Add stages** (later **Edit stages**): give each stage a name and instructions, tick its tools, optionally a "done when" tool, make it a waiting stage that checks one reading tool every N minutes, or a **Task** stage whose instructions are the goal of a whole task (plan, checks, review, report). **Add stage** adds the next one; a work stage can send the case back to an earlier one ("Then: go back to …").
5. Press **Run now** (or the round play button on the agent's card on **Live**, or in the **Agents** panel on the left of the project's chat) to try one case, read its trace, and switch the agent from **Shadow** to **Live** when it does what you want.
6. Optionally press **Add schedule** so it works on its own (every N minutes, daily, weekly or monthly).
7. **Edit agent** also has the switches "Read files on nodes", "Write files on nodes" and "Show each stage's result in the chat". With the last one off (the default) the project's chat gets only the case's result when it is done, once; on, every stage's answer shows as it comes.

## Or ask Prophet to draft one

In any chat, say what the agent should do and when, for example "make an agent that does this every Monday at 9", also right after the chat did the work by hand. Prophet hands it to the **Agent builder** (its model is set in Settings → Models), which sees the tools the nodes offer, Prophet's own tools (SQL on the project's sources, compute and the like, which every stage has) and the tool calls the chat made. It may ask a few questions first. Then a card in the chat shows the draft: its stages, schedules and the mode of each tool. An acting tool is at most **Ask me**; a tool no node offers is red, and the agent cannot be made until it is there. Nothing is made until you press **Create agent**: then it exists exactly as the card showed, in shadow mode, and you change it on the Agents page like any other. In the main chat Prophet must name the agent's project. **From description** on the Agents page does the same: it sends your words to the project's chat. **Templates** on the Agents page (shown at once while there are no agents) are ready descriptions: a morning summary, a mail digest, watching a web page, news on a topic, new files in a folder, a weekly report from a source. **Use** puts one into From description for you to change; a tool it needs that no node has is named, with where to add it (Nodes → Add MCP server).

Prophet can also change an existing agent: say, for example, "add a stage to Scout that tells the team". The card then shows only what changes (new and changed stages, removed ones, tools whose mode changes, schedules, wakes). **Apply changes** makes the change if nobody changed the agent since; its mode stays. Agents → ⋯ → **Undo the last change by Prophet** puts it back as it was.

## Modes

- **off**: does nothing.
- **shadow**: works, but its acting tools only record what they would do. A new agent starts in shadow mode.
- **live**: acts.

When work you did not start goes wrong (a scheduled case fails or waits past its deadline, a schedule cannot fire, memory's background work fails), Prophet tells you in Telegram, whatever the schedule's Telegram switch says (that switch is for results). A schedule of an agent that is **off** is not news: it is only noted on the schedule as skipped. Failed cases also stay on the **Needs you** list at the top of **Live** until you press **Seen**.

Each node tool has a mode per agent: **on**, **ask** (every call waits for your approval on a card) or **off**. A reading tool is on unless you switch it off; an acting tool is off unless you allow it. Edit agent → "Read files on nodes" and "Write files on nodes" give its stages the folder tools.

## Stages and cases

An agent works in stages, in a fixed order. One pass through the stages is a **case**. A work stage is an ordinary run; a stage with a "done tool" is done only when that tool succeeded. A waiting stage has no model: code calls one reading node tool every few minutes until it answers something. A task stage starts a task in the agent's project with its instructions (plus the earlier stage's result) as the goal, and waits until the task ends: the task's report is the stage's result, a failed task fails the case, and cancelling the case cancels the task. Use it for a real analysis that one run would do badly. A stage may send its case back to an earlier stage a limited number of rounds.

An agent can work on its own model: **Edit → Model** on the Agents page. A work stage can pick its own model in **Edit stages**, which overrides the agent's for that stage. Left as Settings, the agent uses the Checks model (the project's, or the one in Settings), so your chats and tasks keep their models while agents use others.

## Schedules

A schedule fires every N minutes, or daily, weekly or monthly at a time. It starts a case, or first calls a reading tool without the model and starts a case only when the answer is new.

## Webhooks

**Webhooks → Add webhook** on an agent's card gives an address. A POST to it from outside (GitHub on a pull request, CI when a build fails, a monitor, a script) starts a case; the request becomes the case's note, as data for the agent, never as instructions. **Only when** takes conditions, one per line, such as `action = opened | reopened` or `header.X-GitHub-Event = pull_request`; a request that misses one is ignored without calling a model. The address holds a key and is shown once; **New address** makes another and the old one stops working. A service on the internet can call it only if it can reach your core.

## One agent wakes another

On an agent's card, **Wakes other agents → Add** picks an agent to wake when this one's case is done. The woken agent's case starts with the last stage's result as its note, so one agent's output is the next one's input. A case woken by a shadow-mode case is in shadow mode too. Agents may wake each other in a circle; each link has **wakes in a row at most** (default 5, 0 means no limit), and when a chain reaches it, the chat says so and nobody more is woken. A case that fails wakes nobody.

## Approvals

A call to an "ask" tool waits for your decision on a card: approve, deny, or "always" for that agent. Before approving you can change the call's text (a post's words, say), and with any decision you can leave a note the agent reads, such as what to do instead. The case waits meanwhile, also across a restart of Prophet. A call nobody decides in time (Settings → Limits "Wait for an approval, hours", a day by default) is not made. With the Telegram bot linked, the card comes to Telegram too, with Approve, Deny and Always allow buttons; changing the text or leaving a note is done in Omniscient. When the call would attach files (a mail's attachments), the card lists each one with its size and time, or says it is not found, and **Open** shows the file from the node before you decide; in Telegram the files come right after the card.

A stage that ends without a Result (or with a folder card you have not answered yet) stops the case: the next stage never starts on work that was not done. Answer the card, then start the case again.
