# Group browser (O4)

The old app opened a group-by or a resample as a tree of groups (size, start, end, duration)
with actions on them. The rewrite had only "Group and aggregate" and "Resample", which collapse
each group into one row. The Groups dock brings the browser back: groups stay whole, and what
you do with them becomes ordinary steps (op records in the tree, code in the script).

![The Groups dock: groups per region and category with start, end, duration, statistics and the correlation with another column; the rows of the selected groups are marked in the data view](../img/groups.png)

## Ops (`engine/ops/groups.py`, category "Groups")

Group keys (`GroupKeys`, shared by all of them): key columns (`by`) and / or a time
column with a time window (`time_column` + `freq`, a `pd.Grouper` like Resample), e.g.
`df.groupby(["sensor", pd.Grouper(key="time", freq="1D")])`. Rows with a missing key are in
no group (pandas' `dropna=True`).

| Op (id) | Params | Code |
|---|---|---|
| Keep groups (`get_groups`) | keys, `keys` (one list of values per group: the key columns' values, then the window's label), `key_types` (typed values per key, `ops.scalars`), `invert` (drop them), `drop_keys` (without the key columns; a time column stays; no key columns: always False) | key columns: `df[pd.MultiIndex.from_frame(df[["k", "s"]]).isin([(1, "a"), (2, "b")])]`, `drop_keys` adds `.drop(columns=["k", "s"])`; with a window see below |
| Filter groups (`filter_groups`) | keys, `func` (size, count, nunique, sum, mean, median, min, max, std, first, last, range), `column` (not for size), `comparison`, `value` + `value_type` | `df[df.groupby(["k"])["x"].transform("mean") > 2.0]`; range of a time column = duration: `... transform("max") - ... transform("min") >= pd.Timedelta(...)` |
| Filter groups by expression (`filter_groups_expr`) | keys, `expr`: a condition on named aggregates, `size` (rows) and `<column>_<aggregate>` (the aggregates above but size: `x_mean`, `t_range`, `` `my col_max` ``) | `df[df.groupby(["k"]).ngroup().notna() & df[[]].assign(size=..., x_mean=...).eval("size > 10 and x_mean < 3")]` (see below) |
| Correlation per group (`group_corr`) | keys, `columns` (empty: all numeric), `statistic` (corr / cov), `method` (pearson / spearman / kendall), `min_periods`, `ddof` (cov) | `df.groupby(["k"])[["x", "y"]].corr(numeric_only=True).reset_index(names=["k", "column"])` |
| Calculate per group (`group_transform`) | keys, `columns`, `func` (the aggregates above, share, zscore, rank, cumsum / cummin / cummax, cumcount, diff / shift / pct_change with `periods`), `suffix` (default `_<func>`) | `df.assign(x_mean=df.groupby(["k"])["x"].transform("mean"))` |

All vectorised (no Python loop over groups or rows); `apply` uses one `groupby` for all
columns of a transform, the generated code repeats `df.groupby(...)` per expression (readable,
one statement). Code recognition finds the `groupby` keys in the statement, tries the
functions and keeps a match only if the op regenerates the same statement (`series.confirm`);
anything else stays custom code. Values the code cannot tell apart are normalised in the
params (suffix `_mean` for mean = default, `periods` only for diff / shift / pct_change, no
column for size, plain key types = `None`), so `parse(to_code) == record` holds.

**Filter groups by expression.** Several conditions in one step, on the group's
aggregates (not per-group Python: the old browser's custom filter function). The condition
is a pandas expression checked by `ops/expressions.py` like Filter rows (no `@`, attributes
from the allowlist; `expressions.names()` lists the names it reads, `is_condition()`: one
line, no assignment); every name must be `size` or `<column>_<aggregate>` (the aggregate is
the part after the last `_`, so column names may contain `_`), else a validation error
names it; a column the frame lacks is an `OpError`. Each named aggregate is one
`groupby(...).transform` (a value per row: its group's), the condition is evaluated
row-wise on a frame of only those columns (`df[[]].assign(...)`: no clash with the table's
own columns), so a group is kept or dropped as a whole:

```python
df = df[
    df.groupby(["k"]).ngroup().notna()
    & df[[]]
    .assign(
        size=df.groupby(["k"])["k"].transform("size"),
        x_mean=df.groupby(["k"])["x"].transform("mean"),
    )
    .eval("size > 10 and x_mean < 3")
]
```

`ngroup().notna()` drops the rows of no group: their aggregates are missing, and with NumPy
dtypes `not x_mean > 3` or `x_mean != 3` would be true for NaN. Durations compare as
numbers: `t_range.dt.total_seconds() > 60`. A project or recipe file whose
condition fails the check loads that step as custom code (blocked until approved), like
Filter rows (`engine.trust`: the other params must be valid). Pinned against a per-group pandas reference on
random data with missing keys and values (`tests/test_ops_groups.py`).

**Correlation per group.** `groupby(...).corr()` / `.cov()` is pandas' own per-group
computation (an `apply` inside pandas): fine for hundreds of groups, slow for hundreds of
thousands. Empty time windows get a block of missing values (like pandas). The label column
is `column`; a key or a column of that name is an `OpError`, and a key column cannot be
one of the matrix columns (a validation error).

The ops are generic registry ops: the MCP tools (`find_ops`, `describe_op`, `batch`) and the
Operations dock offer them without extra code (`tests/test_mcp.py`).

## Dock (`app/docks/groups.py`, bottom, tab with Code)

- Keys: "Group by" (checkable menu of the columns), "Time column" (default: the step's time
  column, `engine.timecol`), "Window" (1min … 1MS or any pandas frequency; empty = no window:
  the time column then only gives start / end / duration), "Statistics of" a column.
- Table: `groups.summarize()` on the view pool (slot "groups"): keys, rows, start, end,
  duration (first / last value of the time column), statistics by the column's kind (numbers:
  count, mean, std, min, max, sum; dates: count, min, max; others: count, distinct). One
  `groupby` over the current step's frame; empty time windows are left out; at most 10,000
  groups (key order), the status line gives the total. Header click sorts the display only.
- "Correlation with" (enabled for a numeric statistics column): one more column, the
  Pearson correlation of the statistics column with another numeric column per group
  (`groups.group_correlations`: `np.bincount` sums of the deviations from the group means
  over the `ngroup()` numbers; no loop over groups; pairs with a missing value skipped,
  fewer than two pairs or a constant column: missing). Checked against `Series.corr` per
  group with missing keys and values.
- Actions on selected groups (`app/groupsteps.py`, Qt-free; one undo step each):
  - Keep selected / Drop selected: one `get_groups` step (selected afterwards).
  - Extract each: one step per group (separate tables; the current step stays selected; more
    than 20 asks first). Extract each without keys (Shift+E, as in the old browser): the same
    with `drop_keys` (disabled when the keys are only a time window).
  - Apply recipe per group: the recipe's code approval and required columns are checked
    first (against the current step's columns: a group has the same ones), then Extract each
    and the recipe on every new step (`RecipeController.apply(..., columns=)`: no extracted
    group is computed just for the check). Two undo steps (extract, recipe).
  - Filter groups… / Calculate per group…: the Operations form of `filter_groups` /
    `group_transform` with the keys (and the statistics column) filled in.
  - "Keep groups where" (a line under the table): a condition for `filter_groups_expr`;
    Enter / Filter… checks it (names, columns: errors in the status line) and opens the
    op's form with keys and condition filled in (preview, then Apply).
  - Double click: preview the group as a new step (the normal Apply / Discard flow).
- Selected groups are marked in the data view (display only: no step, no undo entry): the
  rows `get_groups` would keep (`groups.group_rows`, a boolean mask by row position; the
  exact mask, time windows via `ngroup()`) are computed on the view pool (slot
  "group-marks", 120 ms after the selection settles) and set as row marks of the current
  slot's cutepandas holder (`DataFrameHolder.set_row_marks`, cutepandas >= 0.8: one array
  lookup per painted cell, follows the display sort). The data view scrolls to a marked row
  unless one is visible. An empty selection clears them at once; a new table (keys) or
  another step clears the selection, and a new frame drops the marks. With an older
  cutepandas nothing is marked.
- Time windows: every action keeps (or drops) exactly the rows the table counted for the
  selected groups, any mix of key values and windows, in one `get_groups` step (owner,
  2026-12-15). A window is not rebuilt as a time range: pandas' bins have rules of their own
  (right-labelled frequencies like W, ME, QE, YE, BME bin through the end of the label's day,
  sub-day windows start at the first day's midnight), so the step numbers the groups with the
  same `groupby` that lists them and keeps the rows of the chosen numbers:

  ```python
  groups = df.groupby(["sensor", pd.Grouper(key="time", freq="1W")])
  df = df[
      groups.ngroup().isin(
          groups.size().index.isin([
              ("s1", pd.Timestamp("2024-03-31 00:00:00")),
              ("s4", pd.Timestamp("2024-04-14 00:00:00")),
          ]).nonzero()[0]
      )
  ]
  ```

  (`ngroup()` numbers the rows' groups in the order of `size()`'s index, the empty windows
  of a single time key included.) The local name is unique in a script (`groups2`, …; marimo:
  `_groups`). Pinned by a property test over every offered window plus `1W`, `W-MON`, `1ME`,
  `1QE`, `1YE`, `2W`, `1BME`, random non-midnight times, naive and Europe/Berlin, with and
  without a key column (`tests/test_ops_groups.py`). `apply` converts timestamp keys to the
  column's time zone first (same instants; an Arrow index looks up other zones one by one).
- "Window" lists readable names (1 minute … Year, translated) and takes any typed pandas
  frequency; a typed one is used after a pause (500 ms), not per keystroke.
- Actions work only on a table that belongs to the current step and keys: while a new table
  computes, the selection is cleared and the actions are disabled.
- The dock keeps no frame of its own (it reads the "current" slot's frame when it computes);
  hidden (a tab behind Code) it does no work until shown.

## Limits

- 10M rows (sensor data, string keys, pyarrow): the group table takes about 0.5-2 s (one
  `groupby`, measured with 8 sensors x 1D / 1W / 1min windows, tz-aware, and with 200k batch
  ids), a filter / transform step about 3 s, `get_groups` 0.4-0.6 s (also with 1.3M groups of
  8 sensors x 1min). A groupby over pyarrow strings is the cost; nothing runs on the GUI
  thread.
- Groups with a missing key cannot be listed or chosen (`dropna=True` everywhere); a key value
  without a typed form (`Decimal`, lists) cannot be chosen. Dropping groups keeps the rows of
  no group; Filter groups drops them for every comparison (`!=` too).
- `get_groups` matches key values exactly (`MultiIndex.isin`); float keys work but are
  fragile, as anywhere.

## Ported from the old browser's open list (2026-12-15)

The four parts left open by the first version are built: correlation / covariance per group
(op `group_corr` + the dock's "Correlation with"), extract without the key columns
(`get_groups.drop_keys`, "Extract each without keys", Shift+E), a filter on group aggregates
(`filter_groups_expr`, "Keep groups where"; a per-group Python function stays custom code:
`groupby(...).filter(...)` is slow with many groups and is code to approve), and marking the
selected groups' rows in the data view (cutepandas row marks).
