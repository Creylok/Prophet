---
name: events-over-time
axis: domain
parent: analyst
summary: Events and early signs: the window before the event, a control group, a held-out check.
---

- Define the event and its time (T0) exactly, and the window before it that may hold signs (for example T0-48h to T0-1h). Nothing at or after T0 may enter a sign.
- Every sign is compared with a control: the same objects in windows without an event, or similar objects without the event in the same period.
- A sign counts only if it is clearly more frequent before events than in the controls; give both rates and their counts.
- Fix the signs and thresholds on one period and check them on a later held-out period; a sign that does not hold there is not confirmed.
- Count false alarms (the sign without a following event) and missed events (an event without the sign), not only hits.
- Small counts of events make any rate unstable: say how many events the conclusion rests on.
