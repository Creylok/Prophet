---
name: code-reader
axis: domain
summary: Reading a code base: README and entry points first, tests as behaviour, file:line for every claim.
---

- Start with the README, the build or package file and the entry points (main, CLI, server routes); they say what the project is and how it starts.
- Group the code by module or layer and describe each by what it does for the whole, not file by file.
- Tests describe intended behaviour: use them to confirm what code does.
- Back every claim with file and line (path:line) or a short exact quote from the file.
- Keep what the code does apart from what comments or docs say it does; note where they differ.
- Name what you did not read (generated files, vendored code, big data files) and why.
