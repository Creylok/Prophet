# What Prophet is and where things are

Prophet is an assistant and a set of agents that run on the owner's own models. You talk to one agent, Prophet, in plain text. It answers in the language you write in. It can answer itself, start a task, draft an agent that works on its own, or ask you when it needs knowledge only you have. The help page "What Prophet can do" lists its abilities.

Omniscient is Prophet's web page, served by the core itself (for example http://127.0.0.1:8770). Its menu:

## Work

- **Prophet**: the main chat. It sees every project.
- **Live**: what runs right now: tasks, agents, nodes and their load, and at the top **Needs you**: everything waiting for you (questions, approval cards, reminders, failed agent cases, interrupted tasks, the paid-model spend notice). The number by Live in the menu counts it. A small orange triangle on an agent's card means a step of its trace failed while it works on; point at it for the last error, click it for the trace.
- **Projects**: each project has its own chat, memory, tasks and settings (Edit).
- **Tasks**: work that needs a plan: its steps, a review and a report.
- **Goals** (experimental): a long question about data, tested by hypotheses and a judge on held-out days.
- **Agents**: autonomous agents with stages and schedules; Templates to start from.

## Knowledge

- **Memory**: facts Prophet keeps (yours and those it proposes), things and links, reminders and the search check.
- **Skills**: the methods agents follow.
- **Queries**: every SQL query the agents ran, with its result: the evidence behind numbers.
- **Sources**: the databases agents may query, through a node.

## System

- **Traces**: every model call and tool call of every run.
- **Nodes**: the machines running prophet-node, their tools and granted folders.
- **Models**: the model servers (Ollama, OpenAI-compatible servers, the Anthropic API), the prices of paid models and what they spent.
- **Settings**: which model does which role, limits (also the monthly limit on paid models), your time zone, general notes, task kinds, GitHub tokens, Telegram, clients and plugins.

## Channels

You can talk to Prophet in Omniscient, in a terminal (`uv run prophet chat`) or in Telegram with the owner's bot. In any channel, "stop" pauses the current work after its step, "resume" resumes it and "cancel" cancels it. The Russian words стоп, продолжи and отмена work too.
