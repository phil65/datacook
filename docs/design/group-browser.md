# Group browser (O4)

The old app opened a group-by or a resample as a tree of groups (size, start, end, duration)
with actions on them. The rewrite had only "Group and aggregate" and "Resample", which collapse
each group into one row. The Groups dock brings the browser back: groups stay whole, and what
you do with them becomes ordinary steps (op records in the tree, code in the script).

![The Groups dock: groups per region and month with start, end, duration and statistics](../img/groups.png)

## Ops (`engine/ops/groups.py`, category "Groups")

Group keys (`GroupKeys`, shared by filter and transform): key columns (`by`) and / or a time
column with a time window (`time_column` + `freq`, a `pd.Grouper` like Resample), e.g.
`df.groupby(["sensor", pd.Grouper(key="time", freq="1D")])`. Rows with a missing key are in
no group (pandas' `dropna=True`).

| Op (id) | Params | Code |
|---|---|---|
| Keep groups (`get_groups`) | `by`, `keys` (one list of values per group), `key_types` (typed values per key column, `ops.scalars`), `invert` (drop them) | `df[pd.MultiIndex.from_frame(df[["k", "s"]]).isin([(1, "a"), (2, "b")])]` |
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
  - Apply recipe per group: Extract each, then the chosen library recipe on every new step
    (`RecipeController.apply`: the recipe's own column check and undo step).
  - Filter groups… / Calculate per group…: the Operations form of `filter_groups` /
    `group_transform` with the keys (and the statistics column) filled in.
  - Double click: preview the group as a new step (the normal Apply / Discard flow).
- Time windows: a window is a time range, so its steps are `filter_between` on the time column
  with the window's bounds (`groups.window_bounds`: `[label, label + freq)`, or
  `(label - freq, label]` for right-labelled frequencies like W / ME), after a `get_groups` of
  the key columns if there are some. "Keep selected" keeps the range from the first to the
  last selected window (windows in between too); dropping windows is not offered.
- The dock keeps no frame of its own (it reads the "current" slot's frame when it computes);
  hidden (a tab behind Code) it does no work until shown.

## Limits

- 10M rows (sensor data, string keys, pyarrow): the group table takes about 1-2 s (one
  `groupby`, measured with 8 sensors x 1D windows and with 200k batch ids), a filter / transform
  step about 3 s, `get_groups` 0.5 s. A groupby over pyarrow strings is the cost; nothing runs
  on the GUI thread.
- Groups with a missing key cannot be listed or chosen (`dropna=True` everywhere); a key value
  without a typed form (`Decimal`, lists) cannot be chosen.
- `get_groups` matches key values exactly (`MultiIndex.isin`); float keys work but are
  fragile, as anywhere.
- Per-group correlations / covariances of the old browser and "extract without the key
  column" are not ported (a correlation step per extracted group or a drop-columns step does
  it).
- No highlight of the selected group in the data view: the double click previews it instead.
