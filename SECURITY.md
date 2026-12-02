# Security

## Reporting a problem

Please report a vulnerability privately, through **Security → Report a
vulnerability** on this repository's GitHub page, not in a public issue. Say
what you found, how to reproduce it, and which version (`/health` shows it).
You will get an answer within a week. A fix goes into the next release, and
its CHANGELOG line names the problem once it is out.

Only the latest release is supported.

## What Prophet assumes

Prophet is one owner's system on their own machines. Its design rests on a
few rules (CLAUDE.md, Rules, has them in full):

- **The core stays on a private network.** Omniscient and the nodes use
  plain HTTP on port 8770: keep it on the LAN or a VPN (ZeroTier, WireGuard),
  and never forward it to the internet. Every `/api` route needs a sign-in;
  wrong passwords are slowed per address.
- **Model output never acts on its own.** A model chooses among fixed tools
  with arguments checked in code. Permissions are checked in code, never by
  asking the model. Text from tools, files and the web is data, not
  instructions. Acting tools wait for the owner's approval unless the owner
  turned that off for a while.
- **Nodes are deny-by-default.** A tool a node offers is off until the owner
  enables it, and a changed schema turns it off again. A folder is reachable
  only after the owner grants it. Shell commands run in a sandbox
  (Seatbelt on macOS, bubblewrap on Linux) unless the owner turns on Wild
  mode, at most for two hours.
- **The core never runs code it was not given by the owner.** It updates only
  by the owner's Update button; nodes install code only on the owner's
  Update, an approved plugin version, or an MCP server the owner adds.
- **Secrets stay encrypted.** Passwords and tokens for model servers,
  sources and GitHub are encrypted with a key kept beside the core
  (`~/.config/prophet/secret.key`), never in the database in clear and never
  in logs or traces.

A report that breaks one of these rules is a vulnerability. Something that
needs the owner's own password, or a machine the owner already gave Prophet
full access to, usually is not, but say so if you are unsure.
