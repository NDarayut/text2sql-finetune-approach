# Vendored from xlang-ai/Spider2

Copied 11 Aug 2026 from https://github.com/xlang-ai/Spider2
(`spider2-lite/evaluation_suite/`; see LICENSE at the root of that repo).

Official grading code for Spider2-Lite. Unlike Spider2-Snow, Lite splits into
three backends by `instance_id` prefix -- only one of them is usable without
any external account:

| prefix | count | backend | account needed |
|---|---|---|---|
| `local` | 135 | SQLite, local file | **none** |
| `bq`/`ga` | 205 | BigQuery | GCP project + billing (has a free tier) |
| `sf` | 207 | Snowflake | same shared-account form as Spider2-Snow |

`data/spider2/spider2-lite/resource/databases/sqlite/<db>/*.json` ships only
`sample_rows` (a handful of example rows for prompting), not full data --
real execution needs the actual `.sqlite` files from the README's Google
Drive link, which returned "quota exceeded" on 11 Aug 2026 (shared-link rate
limit, not a permissions issue -- retry later, or fetch via a Google account
that already has quota headroom).
