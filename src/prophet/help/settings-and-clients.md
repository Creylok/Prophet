# Settings, clients and plugins

## Settings

- **Models**: the default model, a model per role, the Speech to text model (your voice as words) and the Embeddings model.
- **Limits**: how much work an agent may do (steps, generations, checks at once, waits), and the monthly limit on paid models (help page "Models"). A change applies to the next run.
- **Time zone**: yours. Prophet tells every model the date and time in it (chats, tasks, agents' stages), so "yesterday", "on Friday" and "tomorrow at 9" mean your days; the earlier messages of a chat carry the time you wrote them, memory search counts days in it, the night tidy runs at night there, and new schedules start in it. It is filled from your browser the first time you open Omniscient; change it here.
- **General notes**: what holds for every project.
- **Task kinds**: how Analysis and General tasks work.
- **GitHub**: read-only tokens for private MCP server and plugin repositories, one per owner. Tick the machines that get each token: only they get it, when they connect. A token set before machines could be ticked goes to every machine until you edit it.
- **Clients**: keys for programs that talk to Prophet (scopes chat, tasks, goals, memory). A key is shown once.
- **Plugins**: programs that add a button, a page or a settings section to Omniscient.
- **Telemetry**: a key for Prometheus. With it, `/metrics` gives the load of every machine (CPU, RAM, swap, disks, network, GPUs with temperature and power) and of the model servers; Prometheus keeps the history and Grafana draws it (`deploy/monitoring` on the server). Without a key there is no `/metrics`. A new key stops the old one.
- **Version**: the release Prophet runs. On a server installed from `deploy/`, a new release shows here (and in the footer) with what changed, and **Update** takes it: a backup, the database changes, a restart; when the new release does not start and changed nothing in the database, Prophet goes back to the old one by itself. Prophet updates only when you press Update.

## Signing in

Omniscient asks for the owner's password. After 5 wrong passwords in a minute (or 20 in 15 minutes) from one address it says "Too many wrong passwords" and waits before it lets that address try again. Behind HTTPS the sign-in cookie is sent only over HTTPS.

## Clients

A client sends `Authorization: Bearer <key>` to `/api/v1` (HTTP), `/api/v1/events` (a live event stream) or `/mcp` (Prophet as an MCP server). A key never opens the owner's settings, sources, models, machines or approvals.

## Plugins

Add a plugin in Settings → Plugins by its folder on GitHub (`https://github.com/<owner>/<repo>`, or `.../tree/<branch or tag>/<folder>`; a private repository needs a GitHub token for its owner) and the node that installs it. The node clones it into `~/Prophet/Plugins/<id>` and runs its server there while the plugin is on; it takes a new version only when you approve it, and deletes the folder when you remove the plugin. Put the plugin's secrets in that node's config. Its script runs in Omniscient with your rights, so add only plugins you trust.

Prophet looks for new versions at each plugin's source every day; change it under Plugins ("Look for new versions every … minutes", 0 never). A new version waits as "new version" until you approve it, and a dot shows by Settings in the menu. "Later" takes the dot away until another version comes; the version still waits under Plugins. Open Omniscient with `?safe` to load no plugin. The contract for plugin authors is docs/plugins.md in the repository.
