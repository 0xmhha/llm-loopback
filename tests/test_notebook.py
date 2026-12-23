"""Unit tests for llm_loopback.notebook (no kernel)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_loopback.contracts import (
    CellOutput,
    CellResult,
    CellStatus,
    CellType,
    NotebookError,
    OutputKind,
)
from llm_loopback.notebook import (
    SKIP_COMMENT_PREFIX,
    Notebook,
    load_notebook,
    prepare_source,
    select_cells,
    summarize,
    write_executed_notebook,
)

FIXTURES = Path(__file__).parent / "fixtures" / "notebook"


@pytest.fixture
def basic() -> Notebook:
    return load_notebook(FIXTURES / "basic.ipynb")


def _write_notebook(path: Path, cells: list[dict[str, Any]], **extra: Any) -> Path:
    document = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5, **extra}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _code(source: str | list[str]) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source,
        "outputs": [],
        "execution_count": None,
    }


# --- load_notebook ---------------------------------------------------------------------


def test_load_basic_notebook(basic: Notebook) -> None:
    assert basic.nbformat == 4
    assert [cell.cell_type for cell in basic.cells] == [
        CellType.MARKDOWN,
        CellType.CODE,
        CellType.CODE,
        CellType.RAW,
        CellType.CODE,
    ]
    assert [cell.index for cell in basic.cells] == [0, 1, 2, 3, 4]
    assert basic.cells[0].source == "# Demo\nIntro text"  # list of strings is joined
    assert basic.cells[2].source.startswith("from openai import OpenAI\n")  # plain string
    assert basic.metadata["kernelspec"] == {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("not_json.ipynb", "not valid JSON"),
        ("no_cells.ipynb", "no 'cells'"),
        ("unknown_cell.ipynb", "unknown cell_type 'heading'"),
        ("nbformat3.ipynb", "nbformat 3"),
        ("missing.ipynb", "cannot read notebook"),
    ],
)
def test_load_rejects_bad_files(name: str, message: str) -> None:
    with pytest.raises(NotebookError, match=message):
        load_notebook(FIXTURES / name)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ([], "top level"),
        ({"cells": [], "metadata": {}}, "nbformat"),
        ({"cells": [], "nbformat": "4"}, "nbformat"),
        ({"cells": [1], "nbformat": 4}, "cell 0 is not an object"),
        ({"cells": [{"cell_type": "code", "source": 5}], "nbformat": 4}, "not text"),
        ({"cells": [], "nbformat": 4, "metadata": []}, "metadata"),
    ],
)
def test_load_rejects_malformed_structure(tmp_path: Path, document: object, message: str) -> None:
    path = tmp_path / "bad.ipynb"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(NotebookError, match=message):
        load_notebook(path)


def test_load_rejects_a_file_over_the_size_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "big.ipynb"
    path.write_text('{"cells": [], "metadata": {}, "nbformat": 4}', encoding="utf-8")
    size = path.stat().st_size
    monkeypatch.setattr("llm_loopback.notebook.MAX_NOTEBOOK_BYTES", size)
    assert load_notebook(path).cells == ()
    monkeypatch.setattr("llm_loopback.notebook.MAX_NOTEBOOK_BYTES", size - 1)
    with pytest.raises(NotebookError, match="larger than"):
        load_notebook(path)


def test_load_rejects_very_deep_nesting(tmp_path: Path) -> None:
    path = tmp_path / "deep.ipynb"
    path.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")
    with pytest.raises(NotebookError, match="nested too deeply"):
        load_notebook(path)


def test_load_defaults_missing_metadata_and_source(tmp_path: Path) -> None:
    path = tmp_path / "min.ipynb"
    path.write_text(json.dumps({"cells": [{"cell_type": "code"}], "nbformat": 4}), encoding="utf-8")
    notebook = load_notebook(path)
    assert notebook.metadata == {}
    assert notebook.cells[0].source == ""


# --- summarize -------------------------------------------------------------------------


def test_summarize_basic_notebook(basic: Notebook) -> None:
    summaries = summarize(basic)
    assert [s.index for s in summaries] == [0, 1, 2, 3, 4]
    setup, call, _, ask = summaries[1], summaries[2], summaries[3], summaries[4]
    assert setup.installs
    assert setup.first_line == "!pip install -q openai"
    assert not setup.calls_llm
    assert call.calls_llm
    assert not call.installs
    assert ask.uses_input
    assert ask.first_line == "name = input('Name? ')"  # first non-empty line
    assert not summaries[0].calls_llm
    assert summaries[0].first_line == "# Demo"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from openai import OpenAI\nc = OpenAI()", True),
        ("c = anthropic.Anthropic()", True),
        ("r = client.messages.create(model='m')", True),
        ("r = client.chat.completions.create(model='m')", True),
        ("c = genai.Client(api_key=k)", True),
        ("r = c.models.generate_content(model='m', contents='x')", True),
        ("llm = ChatOpenAI(model='gpt-4o')", True),
        ("llm = ChatAnthropic(model='x')", True),
        ("llm = ChatGoogleGenerativeAI(model='x')", True),
        ("llm = init_chat_model('openai:gpt-4o')", True),
        ("out = llm.invoke('hi')", True),
        ("for chunk in chat_model.stream('hi'): pass", True),
        ("x = 1 + 1", False),
        ("print('hello')", False),
        ("df.invoke_later()", False),
    ],
)
def test_calls_llm_heuristic(tmp_path: Path, source: str, expected: bool) -> None:
    notebook = load_notebook(_write_notebook(tmp_path / "n.ipynb", [_code(source)]))
    assert summarize(notebook)[0].calls_llm is expected


@pytest.mark.parametrize(
    ("source", "uses_input", "installs"),
    [
        ("x = input('a')", True, False),
        ("import getpass\nk = getpass.getpass('key')", True, False),
        ("from getpass import getpass\nk = getpass()", True, False),
        ("%pip install foo", False, True),
        ("  !pip install foo", False, True),
        ("!uv pip install foo", False, True),
        ("%conda install foo", False, True),
        ("!apt-get install -y ffmpeg", False, True),
        ("!ls -l", False, False),
        ("# !pip install foo", False, False),
        ("%matplotlib inline", False, False),
        ("!pip list", False, False),
        ("!pip show requests", False, False),
        ("x = !pip install foo", False, True),
        ("!echo a; pip install b", False, True),
        ("%%bash\npip install foo", False, True),
        ("%%bash\necho hi", False, False),
    ],
)
def test_input_and_install_flags(
    tmp_path: Path, source: str, uses_input: bool, installs: bool
) -> None:
    notebook = load_notebook(_write_notebook(tmp_path / "n.ipynb", [_code(source)]))
    summary = summarize(notebook)[0]
    assert summary.uses_input is uses_input
    assert summary.installs is installs


def test_first_line_is_truncated(tmp_path: Path) -> None:
    notebook = load_notebook(_write_notebook(tmp_path / "n.ipynb", [_code("x = '" + "a" * 300)]))
    assert len(summarize(notebook)[0].first_line) == 120


# --- select_cells ----------------------------------------------------------------------


def test_select_all_code_cells(basic: Notebook) -> None:
    assert [cell.index for cell in select_cells(basic, None)] == [1, 2, 4]


def test_select_keeps_given_order(basic: Notebook) -> None:
    assert [cell.index for cell in select_cells(basic, [4, 1, 4])] == [4, 1, 4]


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        ([0], "markdown cell"),
        ([3], "raw cell"),
        ([5], "does not exist"),
        ([-1], "does not exist"),
        ([1, 99], "does not exist"),
    ],
)
def test_select_rejects_bad_indices(basic: Notebook, indices: list[int], message: str) -> None:
    with pytest.raises(NotebookError, match=message):
        select_cells(basic, indices)


# --- prepare_source --------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "!pip install openai",
        "!pip3 install openai",
        "%pip install -q openai",
        "!uv pip install openai",
        "%conda install numpy",
        "!apt install ffmpeg",
        "!apt-get install -y ffmpeg",
        "!python -m pip install openai",
        "!sudo apt-get update",
    ],
)
def test_prepare_skips_install_lines(line: str) -> None:
    prepared = prepare_source(f"import os\n{line}\nprint(1)", allow_installs=False)
    assert prepared.skipped_lines == (line,)
    assert prepared.code.split("\n") == [
        "import os",
        f"{SKIP_COMMENT_PREFIX}: {line}",
        "print(1)",
    ]


def test_prepare_keeps_other_lines_and_magics() -> None:
    source = "%matplotlib inline\n!ls\nx = 1  # !pip install nope\n"
    prepared = prepare_source(source, allow_installs=False)
    assert prepared.code == source
    assert prepared.skipped_lines == ()


def test_prepare_allow_installs_keeps_everything() -> None:
    source = "!pip install foo\nprint(1)"
    prepared = prepare_source(source, allow_installs=True)
    assert prepared == prepare_source(source, allow_installs=True)
    assert prepared.code == source
    assert prepared.skipped_lines == ()


def test_prepare_indented_line_stays_valid_python() -> None:
    source = "try:\n    import foo\nexcept ImportError:\n    !pip install foo\n"
    prepared = prepare_source(source, allow_installs=False)
    compile(prepared.code, "<cell>", "exec")  # an empty block would be a SyntaxError
    assert prepared.code.split("\n")[3] == f"    pass  {SKIP_COMMENT_PREFIX}: !pip install foo"
    assert prepared.skipped_lines == ("!pip install foo",)


def test_prepare_handles_backslash_continuation_and_keeps_line_count() -> None:
    source = "!pip install \\\n    openai \\\n    anthropic\nprint('done')"
    prepared = prepare_source(source, allow_installs=False)
    assert prepared.skipped_lines == ("!pip install openai anthropic",)
    assert prepared.code.count("\n") == source.count("\n")
    compile(prepared.code, "<cell>", "exec")
    assert prepared.code.endswith("print('done')")


def test_prepare_reports_every_command_and_keeps_line_count() -> None:
    source = "!pip install a\n\n%pip install b\nx = 1\n"
    prepared = prepare_source(source, allow_installs=False)
    assert prepared.skipped_lines == ("!pip install a", "%pip install b")
    assert prepared.code.count("\n") == source.count("\n")
    assert prepared.code.endswith("x = 1\n")


def test_prepare_preserves_crlf_free_trailing_content() -> None:
    prepared = prepare_source("", allow_installs=False)
    assert prepared.code == ""
    assert prepared.skipped_lines == ()


# --- write_executed_notebook -----------------------------------------------------------


def _result(index: int, *outputs: CellOutput, **kwargs: Any) -> CellResult:
    return CellResult(
        index=index,
        status=kwargs.pop("status", CellStatus.OK),
        outputs=outputs,
        execution_count=kwargs.pop("execution_count", 1),
        **kwargs,
    )


def test_write_executed_notebook_structure(basic: Notebook, tmp_path: Path) -> None:
    destination = tmp_path / "out" / "executed.ipynb"
    results = [
        _result(
            4,
            CellOutput(OutputKind.STREAM, "hello\nworld\n", stream_name="stdout"),
            execution_count=2,
        ),
        _result(
            2,
            CellOutput(OutputKind.RESULT, "42", data={"text/plain": "42"}),
            CellOutput(
                OutputKind.DISPLAY,
                "<Fig>",
                data={"text/plain": "<Fig>", "image/png": "AAAA"},
            ),
            execution_count=1,
        ),
        _result(
            1,
            CellOutput(OutputKind.ERROR, "Traceback\nValueError: bad"),
            status=CellStatus.ERROR,
            execution_count=3,
            error_name="ValueError",
            error_value="bad",
        ),
    ]
    write_executed_notebook(basic, results, destination)

    written = json.loads(destination.read_text(encoding="utf-8"))
    original = json.loads((FIXTURES / "basic.ipynb").read_text(encoding="utf-8"))
    assert written["nbformat"] == 4
    assert written["metadata"] == original["metadata"]
    assert [c["cell_type"] for c in written["cells"]] == [c["cell_type"] for c in original["cells"]]
    assert [c["id"] for c in written["cells"]] == [c["id"] for c in original["cells"]]
    assert written["cells"][0] == original["cells"][0]  # markdown untouched
    assert written["cells"][3] == original["cells"][3]  # raw untouched
    assert written["cells"][1]["source"] == original["cells"][1]["source"]
    assert written["cells"][1]["metadata"] == {"tags": ["setup"]}

    cell1, cell2, cell4 = written["cells"][1], written["cells"][2], written["cells"][4]
    assert cell1["execution_count"] == 3
    assert cell1["outputs"] == [
        {
            "output_type": "error",
            "ename": "ValueError",
            "evalue": "bad",
            "traceback": ["Traceback", "ValueError: bad"],
        }
    ]
    assert cell2["execution_count"] == 1
    assert cell2["outputs"][0] == {
        "output_type": "execute_result",
        "data": {"text/plain": "42"},
        "metadata": {},
        "execution_count": 1,
    }
    assert cell2["outputs"][1]["output_type"] == "display_data"
    assert cell2["outputs"][1]["data"]["image/png"] == "AAAA"
    assert cell4["execution_count"] == 2
    assert cell4["outputs"] == [
        {"output_type": "stream", "name": "stdout", "text": ["hello\n", "world\n"]}
    ]
    assert not list(destination.parent.glob("*.tmp"))  # no temp file left behind


def test_write_leaves_unexecuted_cells_and_source_file_alone(
    basic: Notebook, tmp_path: Path
) -> None:
    copy = tmp_path / "copy.ipynb"
    copy.write_bytes((FIXTURES / "basic.ipynb").read_bytes())
    notebook = load_notebook(copy)
    write_executed_notebook(
        notebook,
        [_result(4, CellOutput(OutputKind.STREAM, "x", stream_name="stderr"))],
        tmp_path / "o.ipynb",
    )
    assert copy.read_bytes() == (FIXTURES / "basic.ipynb").read_bytes()
    written = json.loads((tmp_path / "o.ipynb").read_text(encoding="utf-8"))
    assert written["cells"][2]["outputs"] == []
    assert written["cells"][4]["outputs"][0]["name"] == "stderr"
    reloaded = load_notebook(tmp_path / "o.ipynb")
    assert [c.source for c in reloaded.cells] == [c.source for c in basic.cells]


def test_write_overwrites_destination_atomically(basic: Notebook, tmp_path: Path) -> None:
    destination = tmp_path / "executed.ipynb"
    destination.write_text("old", encoding="utf-8")
    write_executed_notebook(basic, [], destination)
    assert json.loads(destination.read_text(encoding="utf-8"))["nbformat"] == 4


def test_write_rejects_results_for_non_code_cells(basic: Notebook, tmp_path: Path) -> None:
    with pytest.raises(NotebookError, match="not a code cell"):
        write_executed_notebook(basic, [_result(0)], tmp_path / "o.ipynb")
    with pytest.raises(NotebookError, match="missing cell 9"):
        write_executed_notebook(basic, [_result(9)], tmp_path / "o.ipynb")
    assert not (tmp_path / "o.ipynb").exists()


def test_write_rejects_changed_source_file(tmp_path: Path) -> None:
    path = _write_notebook(tmp_path / "n.ipynb", [_code("x = 1")])
    notebook = load_notebook(path)
    _write_notebook(path, [_code("x = 1"), _code("y = 2")])
    with pytest.raises(NotebookError, match="changed since"):
        write_executed_notebook(notebook, [], tmp_path / "o.ipynb")


@pytest.mark.parametrize(
    ("original", "changed"),
    [
        ([_code("x = 1")], [_code("x = 2")]),  # same count, different source
        ([_code("x = 1")], [{"cell_type": "markdown", "metadata": {}, "source": "x = 1"}]),
        ([_code("x = 1"), _code("y = 2")], [_code("y = 2"), _code("x = 1")]),  # reordered
    ],
)
def test_write_rejects_file_that_no_longer_matches(
    tmp_path: Path, original: list[dict[str, Any]], changed: list[dict[str, Any]]
) -> None:
    path = _write_notebook(tmp_path / "n.ipynb", original)
    notebook = load_notebook(path)
    _write_notebook(path, changed)
    destination = tmp_path / "o.ipynb"
    with pytest.raises(NotebookError, match="changed since"):
        write_executed_notebook(notebook, [_result(0)], destination)
    assert not destination.exists()


# --- install detection forms ---------------------------------------------------------------

_SKIPPED = SKIP_COMMENT_PREFIX


@pytest.mark.parametrize(
    "line",
    [
        "!pip list",
        "!pip show requests",
        "!pip freeze > requirements.txt",
        "%pip list",
        "!{sys.executable} -m pip list",
        "!{sys.executable} -m pip show requests",
        "!python -m pip freeze",
        "!$PYTHON -m pip --version",
        "!{sys.executable} -c 'print(1)'",
        "y = %pwd",
        "!pipx install foo",
        "!echo pip install foo",
        "!ls && echo done",
        "!uv --version",
        "!conda info",
        "!apt list --installed",
    ],
)
def test_prepare_keeps_non_install_shell_commands(line: str) -> None:
    prepared = prepare_source(f"{line}\nprint(1)", allow_installs=False)
    assert prepared.code == f"{line}\nprint(1)"
    assert prepared.skipped_lines == ()


@pytest.mark.parametrize(
    ("line", "expected_code"),
    [
        ("x = !pip install foo", f"x = []  {_SKIPPED}: x = !pip install foo"),
        ("!echo a; pip install b", f"{_SKIPPED}: !echo a; pip install b"),
        ("!cd sub && pip install y", f"{_SKIPPED}: !cd sub && pip install y"),
        ("!python -m pip install foo", f"{_SKIPPED}: !python -m pip install foo"),
        ("!python3 -m pip uninstall -y foo", f"{_SKIPPED}: !python3 -m pip uninstall -y foo"),
        ("!pip uninstall -y foo", f"{_SKIPPED}: !pip uninstall -y foo"),
        ("!uv pip install foo", f"{_SKIPPED}: !uv pip install foo"),
        ("%uv pip install foo", f"{_SKIPPED}: %uv pip install foo"),
        ("%pip install -q foo", f"{_SKIPPED}: %pip install -q foo"),
        ("%pip --quiet install foo", f"{_SKIPPED}: %pip --quiet install foo"),
        ("%conda install foo", f"{_SKIPPED}: %conda install foo"),
        ("!sudo apt-get install -y x", f"{_SKIPPED}: !sudo apt-get install -y x"),
        ("!true || pip install foo", f"{_SKIPPED}: !true || pip install foo"),
        ("y = %pip install a", f"y = None  {_SKIPPED}: y = %pip install a"),
        ("!{sys.executable} -m pip install x", f"{_SKIPPED}: !{{sys.executable}} -m pip install x"),
        (
            "!{sys.executable} -m pip install -q x",
            f"{_SKIPPED}: !{{sys.executable}} -m pip install -q x",
        ),
        (
            '!"{sys.executable}" -m pip install x',
            f'{_SKIPPED}: !"{{sys.executable}}" -m pip install x',
        ),
        ("!$PYTHON -m pip install x", f"{_SKIPPED}: !$PYTHON -m pip install x"),
        ("!python3.11 -m pip install x", f"{_SKIPPED}: !python3.11 -m pip install x"),
        ("!python -u -m pip install x", f"{_SKIPPED}: !python -u -m pip install x"),
        (
            "!/usr/bin/python3 -m pip uninstall -y x",
            f"{_SKIPPED}: !/usr/bin/python3 -m pip uninstall -y x",
        ),
        (
            '!"$(which python)" -m pip install x',
            f'{_SKIPPED}: !"$(which python)" -m pip install x',
        ),
        ("!${PYTHON} -m pip install x", f"{_SKIPPED}: !${{PYTHON}} -m pip install x"),
        (
            "!{sys.executable} -m uv pip install x",
            f"{_SKIPPED}: !{{sys.executable}} -m uv pip install x",
        ),
        ("!(cd sub && pip install y)", f"{_SKIPPED}: !(cd sub && pip install y)"),
    ],
)
def test_prepare_skips_install_forms(line: str, expected_code: str) -> None:
    prepared = prepare_source(f"a = 1\n{line}\nb = 2", allow_installs=False)
    assert prepared.code == f"a = 1\n{expected_code}\nb = 2"
    assert prepared.skipped_lines == (line,)


def test_prepare_assignment_form_stays_valid_python_and_keeps_target_defined() -> None:
    prepared = prepare_source("lines = !pip install foo\nprint(lines)", allow_installs=False)
    namespace: dict[str, object] = {}
    exec(compile(prepared.code, "<cell>", "exec"), namespace)  # noqa: S102
    assert namespace["lines"] == []


@pytest.mark.parametrize(
    "header",
    ["%%bash", "%%sh", "%%script bash", "%%script /bin/bash --bg", "%%BASH"],
)
def test_prepare_comments_out_installs_in_shell_cells(header: str) -> None:
    source = f"{header}\nset -e\npip install foo\n  apt-get install -y bar\npip list\necho done"
    prepared = prepare_source(source, allow_installs=False)
    assert prepared.code.split("\n") == [
        header,
        "set -e",
        f"{_SKIPPED}: pip install foo",
        f"  {_SKIPPED}: apt-get install -y bar",
        "pip list",
        "echo done",
    ]
    assert prepared.skipped_lines == ("pip install foo", "apt-get install -y bar")


def test_prepare_shell_cell_header_must_be_first_line() -> None:
    source = "x = 1\n%%bash\npip install foo"
    assert prepare_source(source, allow_installs=False).skipped_lines == ()


def test_prepare_preserves_carriage_returns() -> None:
    prepared = prepare_source(
        "a = 1\r\n!pip install \\\r\n  foo\r\nb = 2\r\n", allow_installs=False
    )
    assert prepared.code.split("\n") == [
        "a = 1\r",
        f"{_SKIPPED}: !pip install foo\r",
        f"{_SKIPPED} (continued)\r",
        "b = 2\r",
        "",
    ]


def test_prepare_magic_assignment_defines_target_as_none() -> None:
    prepared = prepare_source("y = %pip install a\nprint(y)", allow_installs=False)
    namespace: dict[str, object] = {}
    exec(compile(prepared.code, "<cell>", "exec"), namespace)  # noqa: S102
    assert namespace["y"] is None
    assert prepared.skipped_lines == ("y = %pip install a",)


def test_summarize_flags_interpreter_pip_install(tmp_path: Path) -> None:
    notebook = load_notebook(
        _write_notebook(tmp_path / "n.ipynb", [_code("!{sys.executable} -m pip install x")])
    )
    assert summarize(notebook)[0].installs
