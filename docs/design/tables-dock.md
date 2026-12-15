# Tables dock

The old app had a flat list of the current datasets (Title, Rows, Features, Last operation,
Index). The rewrite folded it into the Steps tree, which shows every step, so nothing answers
"which tables do I have right now?", and merge / concat offer every step of the project as
the second table. This brings the list back.

## Concept (decided with the owner)

A table is the **end of a line of steps**. No new concept, command, flag or project field:
the list is derived from the tree.

- A *line* follows first parents, like the Steps tree (a merge is shown under its first
  input). So a node is a table if it is no node's `parents[0]`.
- Adding a step to a table moves its row along (same position, new content). Adding one to a
  middle step ("Branch from here") starts a second line, so there are two rows.
- A table used as the second (or a later) input of a merge / concat stays listed; the first
  input continues into the result.
- A middle step is not listed. It stays reachable in the Steps tree and in the merge dialog.

## Engine: `engine/tables.py` (Qt-free)

- `table_ids(session)`: the tables, depth first through the first-parent tree in the order of
  `session.roots()` / `children()` (not `nodes()`, whose order differs after a step was
  deleted), so the order matches the Steps tree and a row keeps its place while its line
  grows. No recursion (long lines). `tree_order(session)`: the same for all steps.
- `table_name(session, node_id)`: the nearest `Node.name` on the line, starting at the node;
  else what the line's reader reads (file name and non-default Excel sheet, sample dataset:
  found by the params' widget hints); else the source op's title. The name follows the line:
  name a table "sales", add a step, and the row is still "sales". A name given to a middle
  step for its own sake is followed too. Two branches of one named step share a name; the
  "Last step" column tells them apart.

## Dock: `app/docks/tables.py`

Above "Steps", a quarter of the height (`DockSpec.stretch`). Columns Name (status dot as in
the tree), Last step (op title), Shape; size, errors and comment in the tooltip. The list
never computes anything: the shape is empty until a table was computed once.

- `TablesModel` holds ids and reads the session in `data()`. A structure change touches only
  the rows that differ (no model reset: scroll position and an open editor survive).
- `app.state.current` is set *before* the bridge delivers ADDED / REMOVED, so the widget
  selects the current step again after every sync (`synced`). Row changes caused by a sync do
  not write `current` (`syncing`).
- When the current step is no table, nothing is selected (the Steps tree shows where you are).
- F2 renames the table's last step (`commands.rename`, undoable). No delete: deleting the last
  step would turn the table into the one before it, not remove it.
- `RenameDelegate` (shared with the Steps tree): Qt sets an open editor's text again on every
  `dataChanged`, so a background result used to wipe a rename being typed. It also drops a
  rename whose row shows another table by the time Qt commits it.

## Merge / concat: `app/widgets/tablechooser.py`

Lists the tables; "Show all steps" adds the middle steps (grey) and is checked from the start
if there is no other table. Items are in tree order and concat takes them in the order shown.
A checked middle step stays visible when the box is cleared; nothing hidden is ever chosen.

## Left out

Several tables side by side (O7), one op on several tables (O8), sorting / reordering the list
(O5), a "keep as table" mark for middle steps (only if it turns out to be missed).
