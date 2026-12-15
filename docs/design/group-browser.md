# Group browser (O4)

The old app opened a group-by or a resample as a tree of groups (size, start, end, duration)
with actions on them. The rewrite had only "Group and aggregate" and "Resample", which collapse
each group into one row. The Groups dock brings the browser back: groups stay whole, and what
you do with them becomes ordinary steps (op records in the tree, code in the script).

![The Groups dock: groups per region and month with start, end, duration and statistics](../img/groups.png)

## Ops (`engine/ops/groups.py`, category "Groups")

Group keys (`GroupKeys`, shared by all three): key columns (`by`) and / or a time
column with a time window (`time_column` + `freq`, a `pd.Grouper` like Resample), e.g.
`df.groupby(["sensor", pd.Grouper(key="time", freq="1D")])`. Rows with a missing key are in
no group (pandas' `dropna=True`).

| Op (id) | Params | Code |
|---|---|---|
| Keep groups (`get_groups`) | keys, `keys` (one list of values per group: the key columns' values, then the window's label), `key_types` (typed values per key, `ops.scalars`), `invert` (drop them) | key columns: `df[pd.MultiIndex.from_frame(df[["k", "s"]]).isin([(1, "a"), (2, "b")])]`; with a window see below |
| Filter groups (`filter_groups`) | keys, `func` (size, count, nunique, sum, mean, median, min, max, std, first, last, range), `column` (not for size), `comparison`, `value` + `value_type` | `df[df.groupby(["k"])["x"].transform("mean") > 2.0]`; range of a time column = duration: `... transform("max") - ... transform("min") >= pd.Timedelta(...)` |
| Calculate per group (`group_transform`) | keys, `columns`, `func` (the aggregates above, share, zscore, rank, cumsum / cummin / cummax, cumcount, diff / shift / pct_change with `periods`), `suffix` (default `_<func>`) | `df.assign(x_mean=df.groupby(["k"])["x"].transform("mean"))` |

All vectorised (no Python loop over groups or rows); `apply` uses one `groupby` for all
columns of a transform, the generated code repeats `df.groupby(...)` per expression (readable,
one statement). Code recognition finds the `groupby` keys in the statement, tries the
functions and keeps a match only if the op regenerates the same statement (`series.confirm`);
anything else stays custom code. Values the code cannot tell apart are normalised in the
params (suffix `_mean` for mean = default, `periods` only for diff / shift / pct_change, no
column for size, plain key types = `None`), so `parse(to_code) == record` holds.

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
- Actions on selected groups (`app/groupsteps.py`, Qt-free; one undo step each):
  - Keep selected / Drop selected: one `get_groups` step (selected afterwards).
  - Extract each: one step per group (separate tables; the current step stays selected; more
    than 20 asks first).
  - Apply recipe per group: the recipe's code approval and required columns are checked
    first (against the current step's columns: a group has the same ones), then Extract each
    and the recipe on every new step (`RecipeController.apply(..., columns=)`: no extracted
    group is computed just for the check). Two undo steps (extract, recipe).
  - Filter groups… / Calculate per group…: the Operations form of `filter_groups` /
    `group_transform` with the keys (and the statistics column) filled in.
  - Double click: preview the group as a new step (the normal Apply / Discard flow).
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

## Open (owner decides later)

Parts of the old browser not ported; each would be a small work package of its own.

**Per-group correlations / covariances.** The old browser showed a correlation or covariance
matrix per group. Today: extract the groups, then a Correlation / Covariance step on each
(or "Apply recipe per group" with a recipe of that step). A real port is an op "Correlation
per group" (`df.groupby(keys)[columns].corr()` -> one matrix block per group, the keys as
columns, `reset_index()`), plus a statistics choice "correlation with <column>" in the
dock's table (`groupby(...).corrwith`-like, vectorised per pair of columns).

**Extract without the key column.** Shift+E dropped the key columns from the extracted
tables. Today: a Drop columns step after the extraction. A port would be an option of
`get_groups` (`drop_keys: bool`, code `.drop(columns=[...])` after the mask) and a dock
action "Extract each without keys"; for a window only the key columns are dropped (the time
column stays).

**Custom filter functions.** The old browser filtered groups with a Python function of the
group. Today: Filter groups by one aggregate and comparison; several conditions are several
steps. A port is a `filter_groups` variant with a pandas expression on the group's
aggregates (`size > 10 and x_mean < 3`, checked by `ops/expressions.py`, computed with
`transform` per named aggregate), or a custom-code step with `groupby(...).filter(...)`
(per-group Python: slow with many groups, and it is code to approve).

**Highlight the selected group in the data view.** Selecting a group could mark its rows in
the data view. It needs the rows' positions (`ngroup()` over the whole frame, as in
`get_groups`, on the view pool) and a row filter or a row colour in cutepandas' model for a
display-only selection (like the display-only sort). Today a double click previews the
group as a new step (Apply / Discard).
