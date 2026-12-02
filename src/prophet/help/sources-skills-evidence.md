# Sources, skills and evidence

## Sources

A source is a database the agents query: ClickHouse, PostgreSQL or MS SQL Server. Add one on the Sources page: a name, what it holds, the address, the user, the password and the node that runs its queries. The agents get a tool `query_<name>`, one SELECT per call. Read-only is enforced by the database user, not by the model: ClickHouse needs `readonly = 2`; for PostgreSQL and MS SQL Server the node refuses a role that may write. Passwords are kept encrypted in the core. A project's Edit chooses which sources it uses.

A source can also be **a folder of files** (type "Files in a folder"): CSV, Excel, Parquet or JSON files on a node, in a folder granted to Prophet for reading (ask Prophet in a chat to read it, and allow it). The address is the folder, such as `~/Data/sales`; there is no user or password. Each file in the folder, and in its subfolders one level down, is a table in schema `main`, named from the file: `Sales 2025.csv` is `main.sales_2025`, an Excel file with several sheets is one table per sheet (`main.plan_q1`, `main.plan_q2`), and the first row of a sheet is its header. `main._files` lists the files, their tables, rows, and why a file could not be read. The node reads them with DuckDB, loads them again when a file changes, and lets a query read nothing else: no other file, no writes, one SELECT per call. A CSV saved by Excel in Windows-1251 is read too. describe_source, evidence and Re-check work as for databases. Taking the folder's grant back closes the source. A node on 32-bit ARM cannot read files as SQL.

### Query templates

A source can keep **query templates**: SQL written once by a person, with typed values in it. Add one on the Sources page (a source's **Query templates**, then **Add template**): a name, what it measures, one SELECT with `{name}` placeholders, and its parameters as JSON, each with a name and a type (`date`, `integer`, `number`, `text`, `text_list`, `integer_list`), and if you like a description, a default and the allowed `choices`. Saving refuses SQL that uses a placeholder the list does not have, and a listed parameter the SQL never uses.

A source with templates gives the models one more tool, `template_<name>`, beside `query_<name>`. They call it with a template's name and values; they never see or change its SQL. The code checks every value against its type (a date as YYYY-MM-DD, text without quotes, backslashes or comments, a value among the choices), writes it into the SQL as a literal of that database (a list as an array, or `(…)` on SQL Server), and the query runs like any other: through the same checks, on the source's node, kept as a query with a number that Re-check can run again. This is for measures that are easy to get wrong when written from scratch: write them once, check them, and let the models fill in only the values.

**Try** runs a template with values on the Sources page and shows its first 50 rows and the SQL as run. Compare its numbers with ones you know, then **Mark checked**: the models are told which templates are checked. Changing a template's SQL or parameters takes the mark off; changing its description does not.

### Lessons from SQL errors

Each source has **Lessons** on the Sources page: short rules about writing SQL on that database, learned from its own errors in past tasks, such as "`toDay` does not exist: use `toDayOfMonth`" or "an aggregate cannot be in WHERE: compute it in a subquery". A lesson comes only from what the database itself said: a query it refused for how it was written (an unknown function or column, an aggregate in the wrong place), followed in the same step by a query it accepted that is mostly the same SQL. Time, memory and row limits, and a query that ran but counted the wrong thing, teach nothing.

A new lesson is only watched: it has no words and the models do not see it. Once the same mistake was fixed in three different tasks, the role Lessons (Settings → Models) writes it in one sentence, and code checks the sentence: it names what the database named, and every other name in it is in a query the database accepted. Then the lesson is shown to the models with the source's tool, at most 12 per source. Only finished tasks teach; a task marked 👎, or whose review disputed findings, teaches nothing, and a 👎 given later takes its part back. A lesson whose mistake is made anyway in most later tasks goes off. On the Sources page the owner can change a lesson's words (they are then shown as written) or delete it (it is not learned again). Logic a database accepts but that is easy to get wrong belongs in the project's notes, not in lessons.

## Queries: the evidence

Every query and its result are kept (Queries page): the SQL, columns, up to 500 rows and a checksum of the whole result. Answers cite numbers as "(query #12)". Re-check runs the same SQL again and says whether the result is the same.

## Skills

A skill is the method an agent follows, as short rules in its prompt; it never changes what an agent may do. Three kinds:

- **Knowledge**, a tree from general to specific; a step gets the skill and every skill above it.
- **How to do a step**: plan, check, helper, review, report, for a task kind.
- **How to use a source**, for steps that may query that kind of source.

Edit skills on the Skills page; every save is a new version. Skills → Add standard skills adds the ones shipped with Prophet. Drop skill files or Agent Skills folders on the page to import your own.

## Traces

Every model call and tool call of every run is on the Traces page, with its input, output, tokens and time.

Each run is named by what it answers: a chat question, a task's step ("Task #12: Codes"), a check's helper ("Task #12 helper of "Codes": its job"), the step judge ("Task #12 step judge: Codes"), an agent's stage, a goal's hypotheses, or a background memory job.
