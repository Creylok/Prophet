# Models

## Model servers

The Models page lists the servers in the pool: Ollama, an OpenAI-compatible server (llama.cpp, vLLM, LM Studio) or the Anthropic API. A call goes to a healthy server that has the model and a free slot; a server that cannot be reached is skipped for a while. Click a model to switch it off: a model that is off is never used.

A server's **Edit** changes any of its fields in place: API, name, address, API key, context and parallel calls. It stays the same server, so the roles, agents, stages and chats that chose its models keep them; nothing needs choosing again. The stored key is never shown: leave the key field empty to keep it, or paste a new one to replace it (a Claude server always keeps one).

For an OpenAI-compatible server, the context size is the server's own (llama-server `-c`), and llama-server needs `--jinja` for tool calls.

## What paid models cost

Each server on the Models page has **Prices, dollars per million tokens**. A Claude model of the Anthropic API has its known price (marked "known"); you can give it another, and **Known** goes back to it. A model of any other server is free until you give it a price ("Give a model a price…"), as for a paid OpenAI-compatible service; both prices 0 make a model free again. Each call's cost is worked out from the tokens it used (Claude's cached tokens at their own rates) and kept in its trace.

The **Paid models** panel at the top of the Models page shows the spend today and this month (in your time zone), by model and by what spent it (chats, tasks, Prophet's memory work, each agent). Live shows today and this month too.

Settings → Limits has the **monthly limit** on paid models, in dollars (empty: no limit). Once this month's spend passes 80% of it, Prophet tells you once, in Telegram and on the "Needs you" list (Seen takes it off). At the limit paid models are skipped as if no server had them until the month ends: a choice with a second model (**If it has no server**) is answered by it, and with no free model left the call fails with "monthly limit reached". Raising or clearing the limit lets paid models answer again at once.

## Roles

Settings → Models chooses the default model and, if you want, a model for each role: plan, checks, step judge, combine, review, report, chat, goal hypotheses, memory, the Agent builder and Lessons (skill fixes from a report you marked 👎). A role left empty uses the default. A Development task has four roles of its own (Development: plan, steps, review, report); one left empty takes the model of Plan, Checks, Review or Report, so code work can have its own models without changing other tasks. A project can choose its own models in its Edit. An agent, and each of its stages, can choose its own model on the Agents page; it overrides these for that agent's work only.

Under each model is a second field, **If it has no server**: the model used only when no server has the first one (its machine is off or asleep, the server restarts, or you switched the model off). For example a local Qwen first and a Claude model second. The answer then says so in small print ("Answered by …"), and the trace marks the call. If neither has a server, a chat fails after two retries; an agent's stage waits up to about an hour before its case fails.

## Speech to text

The Speech to text model turns your voice into words. With one chosen, a microphone button appears by the chat field (click, speak, click again: the words go into the field for you to read, fix and send), and a voice message to the Telegram bot is answered as if you had typed it, after the bot shows what it heard ("🎙 …"). It needs an OpenAI-compatible model server that answers /v1/audio/transcriptions, added on the Models page with the kind OpenAI-compatible: for example speaches (faster-whisper in Docker), whisper.cpp's server, or the OpenAI or Groq API. Pick the model by the name the server lists. Ollama has no speech to text. The sound passes through Prophet and is never kept; each transcription shows in Traces as "Speech to text". With no model there is no microphone, and Telegram voice messages are kept as files. Browsers give the microphone only over https or on the machine itself (127.0.0.1); from a phone or a tablet on the network, speak to the Telegram bot instead.

## Embeddings

The Embeddings model turns memory into vectors so that search_memory finds things by meaning. bge-m3 in Ollama is a good choice (`ollama pull bge-m3`). It is one model for all projects, never replaced by another. Changing it indexes all memory again in the background. With no Embeddings model, memory is searched by words only. Settings shows how many memory chunks are indexed.
