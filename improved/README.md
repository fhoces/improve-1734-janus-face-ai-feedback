# The Janus face of AI feedback (Tong, Jia, Luo and Fang, 2021): code written from the paper

The report is [../IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

## Input layout (one folder, two CSV files with a header, names set in `code/settings.json`)

- `employees.csv`, one row per employee in the experiment: employee_id, group (1 to 4, as in Section 3.2), age, education (1 high school,
  2 college), prior_call_center (0/1), tenure_months, pre_manager_id (the manager who gave feedback in the month before the experiment).
- `daily_collections.csv`, one row per employee and day: employee_id, date (YYYY-MM-DD), amount (blank when no amount is recorded). The run
  stops if an employee and a day appear twice.

## What each file does

- `code/pipeline.py`: the steps. Average daily amount per employee in the 30-day experiment month and in the 30 days before; the four group
  means; the pooled means of Groups 1 and 2 against 3 and 4 and the percent; the disclosure comparison; the six columns of Table 2 by least
  squares with robust standard errors; the randomization check of Table 1 Panel B.
- `code/run_all.py`: one command for all steps. `code/settings.json`: every open choice as a switch (see `out/choices.tsv`).
- `test/make_fake.py`: made-up files shaped as the paper describes the records. `test/test_all.py`: the checks and the planted errors.
