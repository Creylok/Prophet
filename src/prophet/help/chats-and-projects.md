# Chats and projects

## The main chat

The Prophet page is the main chat. It is one conversation for every channel (Omniscient, terminal, Telegram). It sees the list of projects and opens a project's memory when a question is about it. To work in a project from the main chat, name it: "по Website: …".

An answer in Omniscient appears while the model writes it, under the question; when it is done, the saved answer takes its place with its marks (such as a number no query backs). A step that ends in a tool call instead of an answer is cleared from there. Tasks and agents write whole answers.

When a chat has many tools (over 30: Prophet's own, every source and every allowed node tool), each call offers only some of them, so a smaller model does not get lost: Prophet's core tools, and the groups the conversation needs. A group (files, data sources, agents, model servers, and each MCP server of a node) is offered when your last messages use its words ("файл", "сколько", "в интернете", "почта", a source's or server's name), when the chat used one of its tools in its last three answers or in the last day, or when the model opens it with open_tools, which lists the closed groups. A node's MCP server can add its own words: a tool description that ends with a line "Words: свет, ламп, подсветк" opens that server's group when your messages use them (stems, any language). If Prophet seems not to know a tool, name it or what it is for.

## Long answers: a script, a fix

An answer may take many steps, for example writing a script, running it and fixing it until it works. Each answer has its steps (Settings → Limits, Chat, "Steps per answer"); when they run out, or the model's context fills up, the model writes a short legacy (the files it wrote, what works, the last error, what is left) and goes on in a fresh generation, as a task's step does, up to "Generations per check" (Settings → Limits, Tasks). A shell command's long output is shown to the model shortened, mostly its end, where errors are; the trace keeps it whole. When the same call fails the same way three times (the same command with the same error, an edit that does not find its text), Prophet stops and tells you where it is stuck instead of trying again. An answer that ends work on a program (a .py, .sh, .js… file Prophet wrote or changed) with no command run after the last change goes back to the model once, to run it (or its tests, or a syntax check) first, or to say why it cannot. An edit forgives line numbers copied from a file, spaces at line ends and a different indent, as long as the piece is still found once, and shows the changed lines. For work of several steps the model may keep a plan (the plan tool: a few things to do, each todo, doing or done); it sees the plan on every call and in a new generation, and its run's card on Live shows "plan 2/5", the items in its tooltip. After an answer that ran out of steps or got stuck, write "продолжай" (or "resume"): the same work goes on with fresh steps from its legacy, not from the start.

## Where an answer comes from

Under an answer that looked things up there is a small link **Sources · N** next to the thumb buttons. It is folded; press it to see the sources as chips: a fact, a message (from a chat or from Telegram through a plugin), a file with its line and machine, a saved query, a web page, an earlier task. Press a chip to see the piece of it the answer draws on, with that part marked, and **Open in Memory**, **Open the task**, **Open the query** or **Open the page**. Press the link again to fold it.

The sources are worked out by code when the answer is saved, from what the run's tools really returned (its trace), never from what the model says: a piece counts when it shares words with the answer, and every query the run saved counts. "It also looked at N more pieces" counts what it read and did not use. Words in quotes in the answer (four words or more) are checked word for word against what the tools returned and what you wrote; a quote not found there is named on the link in amber ("· 1 quote not found") and in the open panel, because the model may have mixed it up. An answer that looked nothing up says **No sources**: it is from the model's own knowledge. In Telegram an answer that looked things up ends with one line, "Sources: …", and a line for each quote not found.

## New topic and Retry

A chat sends the model its recent messages with each question. **New topic** (above the chat field) draws a line: questions after it start fresh, without the messages before it, which stay on the page and in memory. **Retry** under the last answer asks the same question again; the earlier answer folds into "Earlier answer, asked again" and is no longer sent to the model. Only the last answer of a chat that is not busy can be retried.

## Telegram

Settings → Telegram connects your own bot: paste the token from @BotFather, then press **Link my Telegram** and send the bot the code (or open the link and press Start). The bot answers only your account, only in a private chat.

In the bot, /projects shows buttons: Prophet and each project. Your messages go to the chat you chose, the same chats as in Omniscient, and the bot shows the last two messages of it when you switch. Answers from a project start with its name, such as "[Website] …"; a reply to one of them goes to that project's chat whatever chat you chose. Answers come formatted (bold, lists, links; tables and code in a monospace block); an answer longer than three messages comes as its first part and the whole answer as a file, answer.html, that opens on the phone. Talk to it with a voice message when Settings → Models has a Speech to text model: it shows what it heard ("🎙 …") and goes on as if you had typed it. Send the bot a document, a photo or (with no such model) a voice message (up to 20 MB, Telegram's limit for bots) and it is saved in ~/Prophet/Telegram on a connected machine; the chat is told where, with your caption, and Prophet can read it there (PDF and .docx as text). That folder is granted for reading and writing with no card; Settings → Telegram can move it to another machine or folder. Ask for a file ("send me the report") and Prophet sends it from a granted folder to your Telegram (up to 50 MB). Files pass through Prophet on their way and are never kept there. An answer that looked things up ends with a "Sources: …" line (see "Where an answer comes from"). /prophet goes back to the main chat; /stop, /resume and /cancel control the current run. Questions Prophet asks you arrive there too: reply to the question to answer it. So do the cards that wait for your decision, with buttons: a folder Prophet asks to read or write (Allow, Deny) and an agent's call to an "ask" tool (Approve, Deny, Always allow).

## Projects

A project is one subject of work: its own chat, its own memory, its tasks and goals. Create one on the Projects page. Its **Edit** sets:

- the name and description;
- **memory**: facts Prophet must know about this project's data and terms (up to 4000 characters). Every run in the project gets them;
- the **sources** its chat and tasks may query (none checked: every source not linked to another project);
- up to two **knowledge skills** used when a plan names none;
- **models** for the project's roles, if they should differ from Settings;
- the **task kind** its new tasks get.

To delete a project, type `delete` at the bottom of its **Edit**, press one of the two buttons and confirm. Its own skills and settings are deleted; its tasks, runs and chat stay, without a project. **Delete, keep memory** moves its memory to Everywhere: its facts (with their reminders), things and links, search check questions and what was already indexed become everyone's, a thing named like one already in Everywhere becomes that one, folders it had in memory stay in memory for every chat, and its notes are added at the end of the general notes under the project's name (refused when they would not fit in 4000 characters). **Delete with memory** deletes its memory, facts, things and notes, and folders it had in memory leave memory. A project with agents (delete them or move them to another project first), with goals (delete them on the Goals page first), or with a task or answer still running, waiting for your answer, paused or interrupted is not deleted.

The Prophet page shows a button for each project's chat next to General. Drag a project's button (mouse or finger) to change the order; it is kept for every device, and a new project goes to the end.

## Questions and notes

With a Speech to text model chosen in Settings → Models, the microphone left of the chat field turns your voice into words: click, speak, click again, then read the words and send them. It works over https or on the machine itself (127.0.0.1); a browser gives no microphone to a page on plain http over the network.

Under the chat field, on the right, is the model of the chat. Pick another there: in a project's chat it becomes the project's default model (its tasks use it too; "As Settings" follows Settings), in the main chat it is the default model in Settings. Models per role (Plan, Review, Chat…) are set on the Models page and win over the default.

When an answer depends on something only you know, Prophet asks with a card in the chat and waits for your answer. When the answer is one of a few choices, the card shows them as buttons: tap one, or write your own answer in the chat field, which answers the question while it is open (Esc or × there writes to the chat instead; with several questions open, Reply on a card picks the one). A plain number answers with that option, in Telegram too. The arrow on the card folds it into a strip so you can read the chat; Open brings it back. Prophet may also propose a fact for the project's memory or the general notes; nothing changes until you accept the proposal.

## As task

A chat message can be turned into a task with **As task**. The task runs in the chat's project, and its report comes back into that chat.
