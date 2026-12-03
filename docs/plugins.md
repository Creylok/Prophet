# Writing a Prophet plugin

What Prophet checks and offers a plugin, plugin API version 1. Give it to
whoever builds a plugin, person or agent: a plugin's own `CLAUDE.md` can say
"follow docs/plugins.md in Prophet". It is kept up to date with the code
(`src/prophet/plugins.py`, `pluginApi` in `src/prophet/web/index.html`,
`node/src/prophet_node/plugins.py`); `examples/plugin/` is a whole working
plugin. When this file and the code disagree, the code wins and this file is
fixed.

## 1. What a plugin is

- A plugin lives in **its own repository**. Never change Prophet for it:
  Prophet stays universal and knows nothing about what a plugin does.
- It has up to three parts:
  1. **A folder with the manifest** (`prophet-plugin.json`) and the script it
     names, for example `src/<package>/` in the repository.
  2. **A browser script** (an ES module) in that folder that Omniscient loads
     and calls with `activate(prophet)`. It adds buttons, a page in the menu,
     a section in Settings and so on.
  3. **A small HTTP server**, if the plugin needs one: it takes its key and
     does the plugin's own work (for example speech-to-text with an API key
     kept on its machine).
- The plugin lives on **GitHub**. The owner adds it in Omniscient → Settings →
  Plugins by two things:
  - the folder with the manifest: `https://github.com/<owner>/<repo>` for the
    root of the default branch, or
    `https://github.com/<owner>/<repo>/tree/<branch or tag>/<folder>` (a link
    to the manifest itself, `.../blob/<ref>/<folder>/prophet-plugin.json`,
    works too). The core reads `https://raw.githubusercontent.com/...` with
    the GitHub token the owner set for the repository's owner (Settings →
    GitHub), so a private repository works when there is a token;
  - the **node** that installs it. The node clones the repository into
    `~/Prophet/Plugins/<id>` and runs the server with the manifest's `run` (section 3).

  The core checks the manifest, keeps a copy of the script with its SHA-256,
  and creates a client key with the manifest's scopes. The server's address
  is the manifest's `server`.
- Omniscient always runs **the approved copy** of the script, never the live
  file. The core reads the source again every day (the owner can change how
  often, or press Check). Any change to the manifest or the script waits as
  "new version" until the owner approves it; "Later" only hides the dot by
  Settings until the next version.

## 2. The manifest: `prophet-plugin.json` in the plugin's folder

```json
{
  "id": "voice",
  "name": "Voice",
  "version": "0.4.0",
  "api_version": 1,
  "description": "Talk to Prophet with your voice",
  "homepage": "https://github.com/<owner>/<repo>",
  "scopes": ["chat"],
  "script": "/omniscient.js",
  "connect": "/prophet/connect",
  "run": {"command": "uv", "args": ["run", "voice"]},
  "settings": {
    "type": "object",
    "properties": {
      "language": {"type": "string", "enum": ["ru", "en"], "default": "ru", "title": "Language"},
      "speak_answers": {"type": "boolean", "default": false, "title": "Read answers aloud"},
      "pause_ms": {"type": "integer", "minimum": 200, "maximum": 5000, "default": 800, "title": "Pause, ms"}
    }
  }
}
```

The core refuses the manifest unless all of these hold:

| Field | Rule |
|---|---|
| (any other field) | Not allowed. Only the fields in this table. |
| whole manifest | A JSON object, at most 64 KB. |
| `id` | Required. 1–40 characters: lowercase letters, digits, `-`, starting with a letter or digit. It is also the name of the key, the channel (`client:voice`) and the key in a node's `plugins` config. Never change it. |
| `name` | Required. Text, 1–60 characters. |
| `version` | Required. Text, 1–40 characters. Bump it with every change. |
| `api_version` | Required. A whole number ≥ 1. Use `1`. A higher number than Prophet has is refused. |
| `description` | Optional. Text, up to 300 characters. |
| `homepage` | Optional. An `http://` or `https://` link, up to 300 characters. |
| `scopes` | Optional list from `chat`, `tasks`, `goals`, `memory`. Ask only for what the server needs. No scopes means no key. |
| `script` | Optional. A path from the plugin's folder (the one with the manifest), such as `/omniscient.js` for `<folder>/omniscient.js`. Allowed characters are letters, digits and `._~/-`; no `..`, no `//`, at most 200 characters. The file is at most 2 MB and not empty. |
| `connect` | Optional path on the plugin's server, same rules as `script`. Omniscient POSTs the key there once, to the manifest's `server`. Without `server` the key is shown to copy. |
| `server` | Optional. Where the server listens once the node runs it, such as `http://127.0.0.1:8791`: an `http://` or `https://` address with a host and port, no user, query or fragment, at most 300 characters. Omniscient hands the key there and gives it to the script as `prophet.plugin.address`. A changed one is shown to the owner before approval. |
| `run` | Optional. How a node starts the server when the owner installs the plugin on it: `{"command": "<program>", "args": ["…"]}`, run in the root of the repository's clone. `command` is 1–200 characters; `args` is a list of up to 50 texts. A change to it is shown to the owner before approval. |
| `settings` | Optional. A JSON Schema with exactly `{"type": "object", "properties": {...}}` and nothing else at the top. At most 30 settings. |

Each setting:

- **Name:** lowercase letters, digits and `_`, starting with a letter, at most 40 characters.
- **`type`:** one of `string`, `number`, `integer`, `boolean`.
- **Allowed keys:** only `type`, `title`, `description`, `default`, `enum`, `minimum`, `maximum`, `maxLength`.
- **`title` and `description`:** text, up to 300 characters.
- **`minimum` and `maximum`:** only for `number` and `integer`.
- **`maxLength`:** only for `string`; a whole number from 1 to 2000.
- **`enum`:** 1–50 values of the setting's type; not allowed for `boolean`.
- **`default`:** must fit the type, the limits and the enum. Give every setting a default.
- **No secrets.** Never put an API key, password or token in a setting. The owner and the browser see every setting. Secrets go in the server's environment.

## 3. The plugin's server

1. **CORS.** The owner's browser calls the server from Omniscient's page: it
   POSTs the key to `connect`, and the script may fetch the server's files.
   So every answer (GET, POST, and the OPTIONS preflight) must carry these
   headers:
   - `Access-Control-Allow-Origin: <Omniscient's origin>`;
   - `Access-Control-Allow-Headers: Content-Type`;
   - `Vary: Origin`.

   Never use `*`. Omniscient's origin is Prophet's address, for example
   `http://127.0.0.1:8770`. It can be several addresses, such as the LAN IP
   for a tablet, so take an allowlist from the server's config or environment
   and echo back the request's `Origin` only when it is in the list.
2. **Default origin.** When a Prophet node runs the server, the node sets
   `PROPHET_URL` to the core's address. Use it as the default origin and as
   Prophet's API address. Allow an explicit option, such as `--omniscient`,
   to override it.
3. **Fresh files.** Prophet reads the manifest and the script from the
   plugin's source, not from the server. Plugins added before sources, by the
   server's address, are still read there by the browser: for them, serve the
   manifest at `/prophet-plugin.json` as `application/json` and the script as
   `text/javascript`, both with `Cache-Control: no-store`.
4. **Taking the key.** `POST <connect>` receives
   `{"prophet": "<origin>", "key": "pk_…"}` once: when the owner adds the
   plugin, or approves a version that asks for scopes when it had none. Changed
   scopes keep the same key. A plugin installed from GitHub is usually not
   running yet when the owner adds it, so its server misses that key: once it
   runs, the owner presses **New key** (Settings → Plugins), and `connect`
   receives a new key for the same client. Take a new key at any time and
   use it from then on: the old one stops working.
   - Accept it only when the request's `Origin` is in the allowlist.
   - Store the key in a file with mode `0600`, never in the repository (add
     it to `.gitignore`), and never log it.
   - Answer 200.
   - Do not trust the `prophet` field as an address to call: use the
     configured Prophet address.
   - Without `connect`, the owner copies the key by hand: also accept it from
     the `PROPHET_KEY` environment variable.
5. **Talking to Prophet.** Send `Authorization: Bearer <key>` to `/api/v1/…`
   on Prophet's address:
   - `GET /api/v1/plugin/settings` returns
     `{"plugin", "enabled", "settings"}`. This is how the server reads the
     owner's settings. There is no push event for settings yet: read them
     when needed or poll every few seconds.
   - `POST /api/v1/memory` and `DELETE /api/v1/memory` (scope `memory`) put
     the plugin's own texts into long-term memory and take them out; see the
     README section "Clients". Send messages in pieces of a few thousand
     characters, each under its own key; mark old history `"news": false`.
   - `POST /api/v1/chat`, `GET /api/v1/runs/{id}?wait=60`,
     `GET /api/v1/events` (SSE), and the others in the README section
     "Clients" work within the key's scopes.
   - The key never opens the owner's API (`/api/…` without `v1`).
6. **Secrets.** Keep secrets (for example `GROQ_API_KEY`) in the server's
   environment only. Never send them to Prophet, the browser, logs or the
   repository.
7. **Run under a node.** A Prophet node can start the server and stop it
   with Prophet. To work well under it:
   - Start with one command and no prompts.
   - Print logs to stdout with flush on (`print(..., flush=True)` or
     `python -u`).
   - Exit cleanly on SIGTERM within 5 seconds.
   - Exit with a non-zero code on a fatal error: the node restarts the server
     with backoff.
8. **Bind address.** Bind to `127.0.0.1` and put that address in the
   manifest's `server`. Omniscient then reaches the server through the core and
   the node that runs it (`prophet.plugin.fetch`), from any browser where
   Omniscient opens, with no port or tunnel. Never expose the server to the
   internet.
   - Such a request comes from the node, on the same machine, with the core's
     address (`PROPHET_URL`) as its `Origin`, so the CORS allowlist above
     already lets it in.
   - The node passes it on only to a plugin it runs, only at a loopback
     address, at most 4 MB each way, and waits at most 50 seconds for the answer.
   - The body passes the core and the node in transit only: they never keep or
     log it. Secrets the owner types into the plugin's panel (a sign-in code)
     still end on the plugin's server only.
9. **Microphone pages.** The browser allows the microphone only on `https`
   or `localhost`. Over plain LAN HTTP a tablet gets no microphone, and that
   is expected for now.

A node runs the server in one of two ways.

**Installed from GitHub** (the node the owner picks when adding the plugin):
the node clones the repository into `~/Prophet/Plugins/<id>` at the commit
the owner approved and runs the manifest's `run` command in the root of the
clone. It moves the clone only when the owner approves a new version, and
deletes it when the owner removes the plugin. This is the one case where the
core tells a node to install and run code (owner's decision, 2026-11-06), so
the owner approves every version and sees its `run` before the node takes it.
The node's config gives only the secrets, keyed by the manifest's `id`:

```json
"plugins": {
  "voice": {"env": {"GROQ_API_KEY": "…"}}
}
```

So make the server start from the repository's root with one command, for
example `uv run voice` with `[project.scripts] voice = "voice.server:main"`
in `pyproject.toml`. Add whatever it makes there (`.venv`, caches, its key
file) to `.gitignore`: the clone is the node's, not a place to keep data.
Keep data in a folder of its own, such as `~/.local/share/<id>`.

**From the node's config** (`~/.config/prophet-node/config.json`), as before,
when the owner runs it from elsewhere:

```json
"plugins": {
  "voice": {"command": "uvx", "args": ["--from", "git+https://github.com/<owner>/<repo>@v0.4.0", "voice"],
            "env": {"GROQ_API_KEY": "…"}, "cwd": "~/voice"}
}
```

A `command` in the config wins over `run`; for an installed plugin its `cwd`
is the clone unless the config gives one. Pin releases with git tags.

## 4. The browser script: `export function activate(prophet)`

- **Self-contained.** It is one ES module. Do not `import` other files from
  the plugin's server and do not load remote code: only the approved file is
  checked by its SHA-256. Bundle everything into this one file, at most 2 MB.
- **Your server.** Call the plugin's own server with
  `prophet.plugin.fetch(path, init)`, which takes what `window.fetch` takes
  and returns its `Response`. For a server at `127.0.0.1` it goes through the
  core and the node that runs it (section 3, item 8); for any other address it
  calls `prophet.plugin.address + path` directly. Do not fetch
  `prophet.plugin.address` yourself: the owner's browser is often on another
  machine than the node.
- **Big assets.** Fetch big assets (a Vosk model, sounds) from the plugin's
  own server at run time with `prophet.plugin.fetch`. `prophet.plugin.address`
  is `null` when the manifest has no `server`.
- **No throwing.** `activate` must not throw. If it does, Settings → Plugins
  shows "failed to start" and none of the plugin's UI appears. Catch your own
  errors.
- **Owner's rights.** The script runs with the owner's rights. Use only the
  `prophet` API below and Omniscient's CSS classes. Do not change
  Omniscient's own DOM or call internal functions: they change without
  notice.
- **Styles.** Use Omniscient's classes so the plugin fits the light and dark
  themes:
  - `btn`, `btn-primary`, `btn-sm`, `btn-ghost`;
  - `input`, `label`, `hint`;
  - `panel`, `section-title`;
  - zinc colours, with blue only for the main button.

The API, version 1:

| Call | Does |
|---|---|
| `prophet.version` | `1` |
| `prophet.plugin` | `{name, version, address, fetch}` of this plugin; `address` is its server, or `null` |
| `prophet.plugin.fetch(path, init)` | A request to the plugin's own server, as `window.fetch` takes it; `path` starts with `/`. Through the core and its node when the server listens on `127.0.0.1`. |
| `prophet.ui.composerButton({icon, title, label, onClick})` | A button by the message field. Returns `{button, remove}`. |
| `prophet.ui.page({id, title, icon, render})` | A page in the left menu under Plugins. `id` uses the same rule as the manifest id. `render(body)` runs the first time the page opens. Returns `{section, body, open, remove}`. |
| `prophet.ui.settingsSection({title, render})` | A section in Settings below Plugins. Returns `{section, body, remove}`. |
| `prophet.composer.text`, `.insert(text)`, `.send(text)` | Read the message field; add text for the owner to check and send; or send it as the owner. |
| `prophet.on(event, fn)` | Events: `sent {runId, text, project}`, `message {id, role, content, runId, taskId, project}`, `page {tab}`, `theme {dark}`, `settings {...}` (after the owner saves in the modal). Returns a function that stops listening. |
| `prophet.context()` | `{tab, project, dark}`. On a plugin page, `tab` is `plugin:<id>:<page id>`. |
| `prophet.settings()` | This plugin's settings, as at page load or the last `settings` event. |
| `prophet.api(path, opts)` | The owner's API (`/api/…`). The body is a JSON string; the answer is parsed JSON. |

Icons: `mic`, `wave`, `spark`, `plus`, `list`, `chart`, `puzzle`.

Prefer `composer.insert` over `composer.send`, so the owner sees the text
first. Send directly only when the owner switched that on in a setting.

### Settings as a page in the menu

1. Call `prophet.ui.page({id: "settings", title: "<name>", icon: "mic", render})`.
2. In `render(body)`, draw one field per setting in the manifest. Fill them
   from `prophet.settings()`.
3. Save the values:

   ```js
   const { plugins } = await prophet.api("/api/plugins");
   const me = plugins.find(p => p.name === prophet.plugin.name);
   await prophet.api(`/api/plugins/${me.id}/settings`, { method: "PUT", body: JSON.stringify({ values }) });
   ```

   A failed save throws with the reason, for example a value that does not
   fit; show it by the form. `prophet.settings()` gives the new values only
   after a reload, so keep the saved values in the script until then.
4. The modal in Settings → Plugins stays as well. Both write the same values.

## 5. Releasing a change

1. Bump `version` in the manifest. Tag the release if the node installs it from git.
2. Push it to the branch the owner added. A source pinned to a tag (`.../tree/v0.4.0/...`) does not move: the owner adds the new tag. A push that changes neither the manifest nor the script is no new version, so bump `version` even when only the server changed.
3. A plugin installed on a node gets the new commit and a restarted server when the owner approves. Otherwise restart the server, or update the tag in the node's config and run `prophet-node service restart`.
4. Prophet finds the new version on its next check (every day unless the owner set another time), or when the owner presses Check. Settings in the menu shows a dot; the owner reads what changed (scopes, script, settings) and presses Approve, or Later.
5. Changed scopes keep the key; a plugin that had no scopes gets a new key through `connect`.
6. The owner reloads Omniscient. Scripts load once per page load.

## 6. Checklist before handing it over

- [ ] The manifest passes every rule in section 2. Settings → Plugins → Add plugin, with the folder's GitHub address, shows no error.
- [ ] The manifest and the script are in one folder, and `script` is a path from it.
- [ ] If the plugin has a server, `run` starts it from the repository's root with nothing installed by hand, and what it writes there is git-ignored.
- [ ] No secrets appear in the manifest, settings, script, logs or repository. The key file is git-ignored and has mode 0600.
- [ ] CORS sends an allowlist of Omniscient's origins (never `*`) and answers OPTIONS. `connect` checks `Origin`.
- [ ] The script is one self-contained file, and `activate` never throws.
- [ ] The UI uses only the `prophet` API and Omniscient's classes, and looks right in light and dark.
- [ ] The server reads `PROPHET_URL`, flushes its logs, exits on SIGTERM, and runs from one command (`uvx …`).
- [ ] With `?safe` in Omniscient's address, Omniscient works without the plugin.
- [ ] Switching the plugin off in Settings stops its server when a node runs it, and switching it on starts it again.
- [ ] Tests run the server offline and check the manifest against these rules. `tests/test_plugins.py` here shows the checks.
