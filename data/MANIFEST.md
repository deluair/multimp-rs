# Input provenance

Exact source files are the public extracts staged under `/tmp/sota-data/` on the benchmark host. The first three are byte-for-byte copies. The last is compressed with `gzip -nc` from the same basename without .gz. Counts exclude headers and include all identifier columns. The staged extracts did not come with upstream query strings or retrieval timestamps. Publisher links identify the series, not a claim that refreshing an API reproduces the extract.

|File|Source and vintage|Rows|Columns|SHA-256 of committed bytes|
|---|---|---:|---:|---|
|fdic_call_2026q3.csv|[FDIC BankFind financials](https://banks.data.fdic.gov/bankfind-suite/financialreporting), REPDTE 20260930|4267|65|fefcfe6c3dc66a1372f05e7043cce60dcf2e94c190dac19b9bf28d6f773e4ea8|
|cms_hcris_fy2024_sth.csv|[CMS hospital cost reports](https://www.cms.gov/data-research/statistics-trends-and-reports/cost-reports), FY2024 short-term hospital extract|2977|18|610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3|
|fed_chgdel_quarterly.csv|[Federal Reserve charge-off and delinquency rates](https://www.federalreserve.gov/releases/chargeoff/), 1985Q1–2026Q3|167|17|c9965de26ea6bf0a48ea9be838138b9149f5d4ab9f34c62e40a8206e8c1ace4e|
|ff49_daily_2000_2026.csv.gz|[Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), 49 daily industry portfolios, 2000-01-03 through 2026-10-30, decimal returns|6748|50|4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33|

Uncompressed ff49_daily_2000_2026.csv SHA-256 is `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`. The 49 series contain 330,652 industry-days. Masking and reshaping for validation occur after hash checks in the benchmark harness.
