---
name: clickhouse-sql
axis: tool
source_kind: clickhouse
summary: Writing ClickHouse SQL that runs the first time.
---

- One statement per call; independent queries go in one answer as several calls and run at the same time.
- Always filter the date first (WHERE on the date or time column), then aggregate in the query (GROUP BY, countIf, sumIf, avgIf, uniqExact); never pull raw rows to count by hand.
- No correlated subqueries: use a JOIN on the full key (for example id and day), window functions, or argMax/argMin.
- Conditional counts: countIf(cond), sumIf(x, cond), avgIf(x, cond); shares: countIf(cond) / count().
- Dates: toDate(t), toStartOfHour(t), toHour(t), toTimeZone(t, 'America/New_York'); literals toDate('2026-10-01'), toDateTime('2026-10-01 00:00:00').
- Percentiles: quantile(0.9)(x), quantiles(0.5, 0.9)(x); median(x).
- An alias defined in SELECT can be used in WHERE and GROUP BY of the same query, but not in another query.
- A heavy query (many days, a self-join of pairs) runs per chunk of days: run the chunks as separate calls in one answer and add the results up.
- On an error read the code: 46 unknown function, 47 unknown identifier (a column or alias), 62 syntax, 43 and 386 types (cast with toInt64, toFloat64, toString). Fix the query; an error is never "no access".
- Open read_skill("clickhouse-sql") for the longer reference.$$,
$$ClickHouse reference for analysts

Names that differ from other SQL:
- count(DISTINCT x) works; uniqExact(x) is the same; uniq(x) is approximate.
- string_agg -> arrayStringConcat(groupArray(x), ','); array_agg -> groupArray(x).
- percentile_cont(0.9) WITHIN GROUP -> quantile(0.9)(x); exact: quantileExact(0.9)(x).
- date_trunc('hour', t) -> toStartOfHour(t); date_trunc('day', t) -> toDate(t) or toStartOfDay(t).
- extract(hour from t) -> toHour(t); extract(dow from t) -> toDayOfWeek(t) (Monday = 1).
- t::date -> toDate(t); cast(x as Float64) or toFloat64(x).
- coalesce works; ifNull(x, 0); nullIf(x, 0).
- CASE WHEN works; multiIf(c1, v1, c2, v2, v_else) is shorter.
- ILIKE works; match(s, 'regexp'); position(s, 'sub').
- Days between: dateDiff('day', a, b); filter out NULL and empty dates first.

Window functions:
- avg(x) OVER (PARTITION BY id ORDER BY d ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING)
  is the average of the 7 earlier rows: a baseline that does not leak the day itself.
- lagInFrame(x) OVER (PARTITION BY id ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING);
  the ORDER BY column must be selected.
- row_number() OVER (PARTITION BY id ORDER BY d).

The first and last of a group without a subquery:
- argMax(value, time) is the value at the latest time; argMin at the earliest.
- min(t), max(t) per group; then JOIN on the group key.

Joins:
- JOIN on every key column (id AND day), or rows multiply.
- Put the smaller table on the right side of the JOIN.
- A self-join of pairs over many days is heavy: run it per chunk of 2-3 days.

Limits:
- LIMIT n BY key keeps n rows per key (for example the top 5 per day); never use it to sample a period you claim to cover.
- WITH x AS (SELECT ...) SELECT ... FROM x: a named subquery; it is run where it is used.
- Large IN lists: use a JOIN on a subquery instead.

Common errors:
- 46 UNKNOWN_FUNCTION: the name is from another dialect; see above.
- 47 UNKNOWN_IDENTIFIER: a column or alias that does not exist at that point; check DESCRIBE TABLE and where the alias is defined.
- 1 / correlated subquery is not supported: rewrite as a JOIN or a window function.
- 386 NO_COMMON_TYPE and 43 ILLEGAL_TYPE_OF_ARGUMENT: cast both sides to one type.
- 62 SYNTAX_ERROR: read the position in the message.
- 159 or 241 (time or memory limit): split the period into chunks.
