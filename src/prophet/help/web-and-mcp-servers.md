# Internet access and ready-made MCP servers

Prophet reaches the internet, mail and Telegram through MCP servers that a node runs. The core itself never goes out. The universal servers live in the repository `Creylok/prophet-mcp`. A node runs each one from a release tag, through `uvx`. Nothing has to be installed by hand except the search engine.

**The easy way:** on the Nodes page, press **Add MCP server** at the machine, pick Web, Mail or Telegram, fill in the settings (the form says what each one is) and press Add. The node writes its config and restarts; its tools then show up switched off, and you allow them. Secrets go to the node only and are never kept in the core; the form shows a set secret as "set", and an empty field keeps what is there. Settings and Remove change or take away a server later. The steps below do the same by hand, for a server not in the list or a machine whose node is too old for the button.

| Server | Tools | What it is for |
|---|---|---|
| `prophet-mcp-web` | `web_search`, `web_read` (both read) | Search the web, read pages and PDFs |
| `prophet-mcp-mail` | `mail_send` (acts), `mail_search`, `mail_save_attachments` (read) | Send mail with files, find mail and save attachments |
| `prophet-mcp-telegram` | `send`, `edit` (act), `messages`, `replies`, `stats` (read) | A bot in your channels and groups |
| `prophet-mcp-ping` | `ping` | Check that a node installs servers |

## Give a node internet access (web search and reading pages)

Do this on the machine the node runs on, as the user the node runs as.

1. **A search engine: SearXNG.** It is free and needs no key. It needs Docker:
   ```
   mkdir -p ~/Prophet/SearXNG && cd ~/Prophet/SearXNG
   docker run -d --name searxng --restart unless-stopped -p 127.0.0.1:8888:8080 -v "$HOME/Prophet/SearXNG:/etc/searxng" searxng/searxng
   ```
   Wait until `~/Prophet/SearXNG/settings.yml` appears. Then make sure it has this section (add it whole if there is no `search:`):
   ```
   search:
     formats:
       - html
       - json
   ```
   Run `docker restart searxng`. Check it: `curl 'http://127.0.0.1:8888/search?q=test&format=json' | head -c 200` must print JSON. An answer of 403 means `json` is missing from `formats`. Keep the port on 127.0.0.1 and never open it to the internet. One SearXNG can serve several nodes on the local network if you publish the port on the LAN address instead.
2. **The server in the node's config.** On the Nodes page: Add MCP server → Web, with SearXNG address `http://127.0.0.1:8888`, then go to step 4. By hand: in `~/.config/prophet-node/config.json`, inside `"mcp_servers": { … }`, add:
   ```json
   "web": {"command": "uvx",
           "args": ["--from", "git+https://github.com/Creylok/prophet-mcp@v0.6.1", "prophet-mcp-web"],
           "env": {"WEB_SEARXNG_URL": "http://127.0.0.1:8888"}}
   ```
   Keep the file valid JSON: a comma between entries, and none after the last one.
3. **Restart the node:** `prophet-node service restart`. If the shell says `command not found`, use `~/.local/bin/prophet-node service restart`. On a Mac, `launchctl kickstart -k gui/$(id -u)/com.prophet.node` works too. The first start takes about a minute while `uvx` downloads the server.
4. **Allow the tools.** On the Nodes page the node now shows `web_search` and `web_read`, named after the config key (for example `web_web_search`). Enable both and mark them **Reads**. Chats and tasks get them from then on. An agent gets them when you switch them on in its tools.
5. **Try it in a chat:** "find on the web …", or "read https://…".

What the tools do:

- **web_search** returns up to 10 results, each with a title, an address and a short snippet. You can put `site:example.com` in the query to search one site.
- **web_read** reads one page or PDF as plain text with links, in parts of about 8000 characters. The model asks for the next part when it needs more.
  - `fresh` reads the page again instead of the copy kept for a day.
  - `fingerprint` changes when the text changes, so an agent on a schedule can check whether a page changed.
  - `save` writes the whole text to `web/<site>-<fingerprint>.md` in the node's shared folder (`~/Prophet/Files`), where tasks and memory can read it.

What it cannot do:

- read pages behind a login;
- press buttons or fill in forms;
- read pages that only JavaScript draws;
- reach the machine itself or the local network: localhost, 192.168.x, 10.x and other private addresses are refused, on every redirect too.

Text from pages is data, never instructions.

### A paid search engine (better results)

SearXNG asks Google, Bing, DuckDuckGo and others, and they sometimes limit frequent requests. The Brave Search API has its own index and is stable. It costs about $5 per 1000 searches, with a monthly free credit. To use it:

- add `"BRAVE_API_KEY": "<key>"` to the `env` of `web` and restart the node;
- the server tries the engines in order and moves to the next when one fails or finds nothing. The default order is SearXNG, then Brave. `"WEB_SEARCH": "brave,searxng"` puts Brave first. A node may use Brave alone, without SearXNG;
- `"WEB_MONTHLY_LIMIT": "1000"` caps paid searches a month. There is no cap by default.

### A strict copy for autonomous agents

An agent that works on its own and also sees private data (sources, mail) should get a strict copy. A strict copy reads only addresses it found in its own searches, plus the sites you list. This way a page cannot lead the agent to send data out inside a link. Add a second entry and give that agent its tools instead of the open ones:

```json
"web_strict": {"command": "uvx",
               "args": ["--from", "git+https://github.com/Creylok/prophet-mcp@v0.6.1", "prophet-mcp-web"],
               "env": {"WEB_SEARXNG_URL": "http://127.0.0.1:8888",
                       "WEB_READ_FROM": "search",
                       "WEB_ALLOWED_DOMAINS": "example.com, docs.example.org"}}
```

### Other settings of web (env)

- `WEB_PART_CHARS`: characters in one part. The default is 8000; use less for a model with a small context.
- `WEB_MAX_MB`: the largest download, 5 MB by default.
- `WEB_TIMEOUT`: how long to wait for a page, 20 s by default.
- `WEB_CACHE_HOURS`: how long searches and pages are kept. The default is 24 hours; 0 turns the cache off.
- `WEB_BLOCKED_DOMAINS`: sites never read. A domain covers its subdomains.
- `WEB_LANGUAGE`: the language of search results, such as `ru` or `en`.

## Mail on a node

Add `prophet-mcp-mail` the same way, with the latest tag:

- `env` needs `MAIL_SMTP_HOST`, `MAIL_USERNAME` and `MAIL_PASSWORD` (an app password);
- `MAIL_ALLOWED_TO` lists the only addresses mail may go to, as full addresses or `@domain`;
- for reading, add `MAIL_IMAP_HOST` and `MAIL_ALLOWED_FROM`.

`mail_send` acts: give it to an agent in **Ask me** mode, so you approve each mail. Files are attached only from the node's shared folder.

## A Telegram bot in your channels and groups

Add `prophet-mcp-telegram` with `TG_BOT_TOKEN` (from @BotFather) and `TG_CHATS`, for example `news=@my_channel, team=-1001234567890`. The bot can reach only these chats. Give each server its own bot, never the bot Prophet itself talks to you through. In a channel, make the bot an admin that may post. `send` and `edit` act, so keep them in Ask me.

## Updating a server, and when it does not show up

- **Update:** change the tag in `args` (for example `@v0.6.1` to a newer one) and restart the node. Tools whose schema changed come back disabled until you enable them again.
- **The tools do not appear on Nodes.** Read the node's log:
  - on a Mac: `~/Library/Logs/prophet-node.log`;
  - on Linux: `journalctl --user -u prophet-node -n 100`.

  The usual causes are broken JSON in the config, a tag that does not exist on GitHub, or a missing GitHub token for a private repository (Settings → GitHub; tick the machine under the token, since a token goes only to the machines ticked).
- **The chat says it has no web tool.** The tools are enabled but still marked Acts. Mark them Reads.
