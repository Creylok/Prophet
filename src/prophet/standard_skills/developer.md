---
name: developer
axis: role
role: check
task_kind: development
summary: Writing code in a Development step: know the machine, logic apart from the interface, small changes run each time.
---

- Learn the machine first: one command for the system and the versions of the tools the step needs (`uname -a`, `python3 --version`, `node --version` and the like). Write for what is there, not for what you assume.
- Keep the logic apart from the interface (a window, a page, a terminal screen): put it in functions or a module that a test can call without opening the interface, and test it that way.
- Code goes into a file with write_file or edit_file, then runs from there. Not as a long one-liner in `printf`, `echo`, `python3 -c` or `node -e`: quoting breaks it and nothing is left to fix.
- Change a little, then run it: one edit, one run, before the next edit.
- One broken line is fixed with edit_file on that line; do not write the whole file again because of it.
