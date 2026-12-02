---
name: postgres-sql
axis: tool
source_kind: postgres
summary: PostgreSQL dialect: dates, date_trunc, generate_series, casts and common errors.
---

- Dates: date_trunc('day', ts) for buckets; ts >= '2026-10-01' AND ts < '2026-11-01' for a period (half-open, no BETWEEN on timestamps); now() is in the server's time zone, so name it with AT TIME ZONE when it matters.
- Days without rows: LEFT JOIN generate_series(start, end, interval '1 day') AS d(day) and coalesce the counts to 0.
- Integer division truncates: cast first, count(*)::numeric / nullif(total, 0), and round(x, 2) only on numeric.
- Shares: sum(x) FILTER (WHERE cond) / count(*) keeps one pass over the table.
- Text matching: ILIKE for case-insensitive; = and LIKE are case-sensitive.
- Top-N per group: row_number() OVER (PARTITION BY g ORDER BY v DESC), then filter on it in an outer query.
- Errors: "column must appear in the GROUP BY clause" means every selected column is grouped or aggregated; "operator does not exist" means cast one side; "division by zero" means nullif the denominator.
- Heavy queries: narrow the period first and check the plan of the query with EXPLAIN only when the query is slow.
