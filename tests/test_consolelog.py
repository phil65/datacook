"""Console cells -> the code of a step (Qt-free, no kernel: protocol messages by hand)."""

import itertools
import textwrap

import pytest

from datacook.app.consolelog import CellLog


class Kernel:
    """Publishes what a kernel would for each cell."""

    def __init__(self) -> None:
        self.log = CellLog()
        self._ids = (f"r{i}" for i in itertools.count())

    def _feed(self, request: str, kind: str, **content: object) -> None:
        self.log.feed({
            "msg_type": kind,
            "parent_header": {"msg_id": request},
            "content": content,
        })

    def run(self, code: str, *, result: bool = False, error: bool = False, idle: bool = True):
        request = next(self._ids)
        self._feed(request, "status", execution_state="busy")
        self._feed(request, "execute_input", code=textwrap.dedent(code), execution_count=1)
        if result:
            self._feed(request, "execute_result", data={})
        if error:
            self._feed(request, "error", ename="ValueError")
        if idle:
            self._feed(request, "status", execution_state="idle")

    def send(self, *, early_reply: bool = False) -> str:
        request = next(self._ids)
        if early_reply:
            self.log.table_sent(request)
            return request
        self._feed(request, "status", execution_state="busy")
        self._feed(request, "status", execution_state="idle")
        self.log.table_sent(request)
        return request


@pytest.fixture
def kernel() -> Kernel:
    result = Kernel()
    result.send()
    return result


def test_cells_that_change_something_become_the_step(kernel) -> None:
    kernel.run("df.head()", result=True)
    kernel.run("limit = 3")
    kernel.run("df = df[df.a > limit]")
    kernel.run("df.insert(0, 'n', 1)")  # an expression without a value changes the table
    kernel.run("print(df)")
    kernel.run("df.pop('b')", result=True)  # shows a column and removes it
    kernel.run("# only a note")
    assert kernel.log.step_code().split("\n") == [
        "limit = 3",
        "df = df[df.a > limit]",
        "df.insert(0, 'n', 1)",
        "df.pop('b')",
    ]


def test_failed_and_running_cells_are_left_out(kernel) -> None:
    kernel.run("df = df.oops()", error=True)
    kernel.run("df = df.slow()", idle=False)
    assert kernel.log.step_code() == ""


def test_ipython_syntax_is_left_out(kernel) -> None:
    kernel.run("%timeit df.sum()")
    kernel.run("!ls")
    kernel.run("df.merge?")
    kernel.run("x = !ls")
    kernel.run("%%writefile scratch.py\ndf = df.written()")
    kernel.run("%%timeit\ndf = df.timed()")
    kernel.run("%matplotlib inline\n%time df = df.dropna()  # sure?")
    kernel.run("%%time\ndf = df.tail()")
    assert kernel.log.step_code() == "df = df.dropna()  # sure?\ndf = df.tail()"


@pytest.mark.parametrize(
    ("code", "result"),
    [
        ("df.info()", False),
        ("df.plot(); plt.show()", False),
        ("len(df)", True),
        ("df.groupby('a').b.sum()", True),
        ("print(df.a.max())", False),
    ],
)
def test_showing_is_no_step(kernel, code, result) -> None:
    kernel.run(code, result=result)
    assert "df" not in kernel.log.step_code().replace("df.plot()", "")


def test_a_value_shown_at_the_end_is_left_out(kernel) -> None:
    kernel.run("df = df.dropna()\ndf.head()", result=True)
    assert kernel.log.step_code() == "df = df.dropna()"


def test_own_functions_may_change_the_table(kernel) -> None:
    kernel.run("add_flag(df)", result=True)
    kernel.run("df.attrs.setdefault('k', 1)", result=True)
    assert kernel.log.step_code() == "add_flag(df)\ndf.attrs.setdefault('k', 1)"


def test_sending_again_starts_over_but_keeps_used_definitions() -> None:
    kernel = Kernel()
    kernel.run("import re; import json")
    kernel.run("import functools\nUNUSED = 1")
    kernel.send()
    kernel.run("top = df.a.max()")
    kernel.run("""
        @functools.cache
        def pattern(text):
            return re.compile(text)

        def clean(df):
            return df[df.s.map(lambda s: bool(pattern("x").match(s)))]
    """)
    kernel.run("df = df.tail()")
    kernel.send()
    kernel.run("df = clean(df)\ndf['top'] = top")
    code = kernel.log.step_code()
    assert code == textwrap.dedent("""
        import re
        import functools
        @functools.cache
        def pattern(text):
            return re.compile(text)
        def clean(df):
            return df[df.s.map(lambda s: bool(pattern("x").match(s)))]
        df = clean(df)
        df['top'] = top""").strip("\n")  # `top` came from the other table: not guessed
    compile(code, "step", "exec")


def _two_tables(*before: str, after: str) -> str:
    """Step code after `before` ran on one table and `after` on the next."""
    kernel = Kernel()
    kernel.send()
    for code in before:
        kernel.run(code)
    kernel.send()
    kernel.run(after)
    return kernel.log.step_code()


def test_a_value_from_the_old_table_is_not_replaced_by_an_older_one() -> None:
    code = _two_tables("n = 10", "n = df.a.median()", after="df = df[df.a > n]")
    assert code == "df = df[df.a > n]"
    code = _two_tables("m = {}", "m.update(df.a)", after="df = df.assign(b=m)")
    assert code == "df = df.assign(b=m)"
    code = _two_tables("m = {}", "m.update(df.a)", "m['b'] = 1", after="df = df.assign(b=m)")
    assert "{}" not in code


def test_earlier_changes_and_submodules_come_along() -> None:
    before = ("import scipy.stats", "import scipy.optimize", "m = {'a': 1}", "m['b'] = 2")
    before = (*before, "other = []", "other.append(1)", "n = 1", "n += 1")
    after = "df['z'] = scipy.stats.zscore(df.a.map(m)) + n"
    assert _two_tables(*before, after=after).split("\n") == [
        "import scipy.stats",
        "import scipy.optimize",
        "m = {'a': 1}",
        "m['b'] = 2",
        "n = 1",
        "n += 1",
        after,
    ]


def test_own_definitions_hide_earlier_ones() -> None:
    kernel = Kernel()
    kernel.run("import numpy as np\nn = 1")
    kernel.send()
    kernel.run("n = 2")
    kernel.run("df = df.head(n) * np.pi")
    assert kernel.log.step_code() == "n = 2\ndf = df.head(n) * np.pi"


def test_restart_forgets_everything(kernel) -> None:
    kernel.run("df = df.dropna()")
    kernel.log.clear()
    assert kernel.log.step_code() == ""


def test_the_reply_may_overtake_the_messages(kernel) -> None:
    request = kernel.send(early_reply=True)
    kernel.run("df = df.old()")  # ran before the table arrived, its messages came late
    assert kernel.log.step_code() == ""
    kernel._feed(request, "status", execution_state="busy")
    kernel.run("df = df.new()")
    assert kernel.log.step_code() == "df = df.new()"
