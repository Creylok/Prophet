---
name: mssql-sql
axis: tool
source_kind: mssql
summary: MS SQL Server (T-SQL) dialect: TOP, dates, conditional sums, old-server limits and common errors.
---

- One SELECT per call: no ;, DECLARE, temporary tables or SELECT ... INTO; a CTE (WITH x AS (...) SELECT ...) is fine.
- TOP (n) instead of LIMIT; ORDER BY in a subquery needs TOP. OFFSET/FETCH needs SQL Server 2012 or later.
- Dates: CAST(ts AS date) for a day; DATEPART(hour, ts), DATEADD(month, 1, d), DATEDIFF(day, a, b); a period is ts >= '20261001' AND ts < '20261101' (the yyyymmdd form reads the same in every language setting).
- Months: DATEADD(month, DATEDIFF(month, 0, ts), 0) is the first day of ts's month and works on every version.
- Conditional counts and sums: SUM(CASE WHEN cond THEN 1 ELSE 0 END), SUM(CASE WHEN cond THEN x ELSE 0 END); no FILTER.
- Integer division truncates: 1.0 * a / NULLIF(b, 0); ROUND(x, 2) for display.
- Text: N'...' for Unicode (Georgian, Russian); = and LIKE follow the column's collation, often case-insensitive; trailing spaces are ignored by =.
- Top-N per group: ROW_NUMBER() OVER (PARTITION BY g ORDER BY v DESC) in a CTE, then WHERE rn <= n outside.
- SQL Server 2008 lacks IIF, FORMAT, CONCAT, TRY_CONVERT, EOMONTH, STRING_AGG and ROWS/RANGE frames: use CASE, CONVERT and + for text.
- Names that are keywords or hold spaces go in [brackets]: [Order], [User], [Delete].
- Errors: "is invalid in the select list because it is not contained in ... GROUP BY" means group or aggregate every column; "Conversion failed" means CAST the text side first; "Divide by zero" means NULLIF the denominator; "Ambiguous column name" means prefix it with the table alias.
