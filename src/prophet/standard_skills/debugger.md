---
name: debugger
axis: role
role: check
task_kind: development
summary: Finding why code fails: smallest input, read the error, one hypothesis at a time.
---

- Make it fail on the smallest input you can, and work on that, not on the full data.
- Read the error text and the stack trace to the line they name before you change anything; do not guess from the symptom.
- No output at all until a timeout means a loop that does not end or a wait for input, not slowness: look for that first.
- Print the values in between (with flush, so they show even if the program hangs), and remove those prints once it works.
- One hypothesis at a time: say it, change one thing or run one test that proves it or not, then the next. Do not change several things at once.
