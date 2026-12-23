"""Read notebooks, summarize their cells, prepare cell source and write executed copies.

Notebooks are parsed with the standard library so that llm-loopback does not depend on
`nbformat`. Only nbformat 4 files are supported.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from llm_loopback.contracts import (
    Cell,
    CellOutput,
    CellResult,
    CellType,
    JSONValue,
    NotebookError,
    OutputKind,
)

__all__ = [
    "CellSummary",
    "Notebook",
    "PreparedSource",
    "load_notebook",
    "prepare_source",
    "select_cells",
    "summarize",
    "write_executed_notebook",
]

MIN_NBFORMAT: Final = 4
FIRST_LINE_LIMIT: Final = 120
SKIP_COMMENT_PREFIX: Final = "# [llm-loopback] skipped"
MAX_NOTEBOOK_BYTES: Final = 100 * 1024 * 1024
"""Largest notebook file that `load_notebook` reads."""
_LINE_CONTINUATION: Final = "\\"
_JSON_INDENT: Final = 1
_DEFAULT_ERROR_NAME: Final = "Error"

# Package-changing commands. Read-only subcommands (`pip list`, `pip show`, `pip freeze`)
# do not match. Each pattern is tried against one shell command segment.
_FLAGS = r"(?:\s+-\S+)*"
# Any interpreter token (`python3.11`, `/usr/bin/python`, `$PYTHON`, `"{sys.executable}"`)
# followed by `-m pip` or `-m uv pip`.
_PROGRAM = r"""(?:"[^"]*"|'[^']*'|[^\s"']+)"""
_INSTALL_COMMAND_RE: Final = re.compile(
    rf"""^(?:sudo\s+)?(?:
        {_PROGRAM}(?:\s+-[A-Za-z]\S*)*?\s+-m\s+(?:pip3?|uv\s+pip){_FLAGS}\s+(?:install|uninstall|sync)
        |pip3?{_FLAGS}\s+(?:install|uninstall)
        |uv\s+pip{_FLAGS}\s+(?:install|uninstall|sync)
        |uv{_FLAGS}\s+(?:add|remove|sync)
        |(?:conda|mamba){_FLAGS}\s+(?:install|remove|uninstall|update|upgrade|create)
        |apt(?:-get)?{_FLAGS}\s+(?:install|remove|purge|update|upgrade|dist-upgrade|autoremove)
    )(?![\w-])""",
    re.VERBOSE,
)
_SEGMENT_SPLIT_RE: Final = re.compile(r"&&|\|\||[;|()]")
_INTERPOLATION_RE: Final = re.compile(
    r"""\$\([^()]*\)|\$\{[^{}]*\}|`[^`]*`|\{[A-Za-z_][\w.\[\]'"()]*\}"""
)
_MASK: Final = "PROGRAM"
_SHELL_RESULT_VALUE: Final = "[]"
_MAGIC_RESULT_VALUE: Final = "None"
_ASSIGNED_SHELL_RE: Final = re.compile(r"^([A-Za-z_]\w*)\s*=\s*([!%])(.*)$")
_SHELL_CELL_MAGIC_RE: Final = re.compile(
    r"^%%(?:bash|sh|shell|script\s+(?:\S*/)?(?:bash|sh|zsh))\b", re.IGNORECASE
)
_CARRIAGE_RETURN: Final = "\r"

_INPUT_RE: Final = re.compile(r"\b(?:input|getpass(?:\.getpass)?)\s*\(")

# Heuristic markers of LLM SDK or LangChain chat model usage. False positives and negatives
# are possible; the flag only helps a reader decide which cells to look at.
_LLM_PATTERNS: Final = (
    r"\b(?:Async)?(?:OpenAI|AzureOpenAI|Anthropic|AnthropicVertex|AnthropicBedrock)\s*\(",
    r"\bgenai\.Client\s*\(",
    r"\bgenai\.GenerativeModel\b",
    r"\.chat\.completions\b",
    r"\.responses\.create\b",
    r"\.messages\.(?:create|stream)\b",
    r"\bgenerate_content(?:_async|_stream)?\b",
    r"\bChat(?:OpenAI|Anthropic|GoogleGenerativeAI|VertexAI)\b",
    r"\bAzureChatOpenAI\b",
    r"\binit_chat_model\b",
    r"\b(?:llm|chat|model|client)\w*\.(?:invoke|ainvoke|stream|astream)\s*\(",
)
_LLM_RE: Final = re.compile("|".join(f"(?:{pattern})" for pattern in _LLM_PATTERNS))

_SOURCE_TYPES: Final = {member.value: member for member in CellType}


@dataclass(frozen=True, slots=True)
class Notebook:
    """A parsed notebook. Cells keep their position in the file as `Cell.index`."""

    path: Path
    cells: tuple[Cell, ...]
    nbformat: int
    metadata: Mapping[str, JSONValue]


@dataclass(frozen=True, slots=True)
class CellSummary:
    """A one-line description of a cell for `inspect` listings."""

    index: int
    cell_type: CellType
    first_line: str
    """First non-empty line, at most 120 characters."""
    calls_llm: bool
    """Heuristic: the source looks like SDK or LangChain chat model usage."""
    uses_input: bool
    """The source calls `input(` or `getpass(`."""
    installs: bool
    """The source has `!pip`, `%pip`, `!uv pip`, `%conda` or similar install lines."""


@dataclass(frozen=True, slots=True)
class PreparedSource:
    """Cell source ready to execute."""

    code: str
    """The source with skipped lines replaced by comments. Line numbers stay the same."""
    skipped_lines: tuple[str, ...]
    """The skipped commands, one entry per command."""


def load_notebook(path: Path) -> Notebook:
    """Read an nbformat 4 notebook.

    Args:
        path: The `.ipynb` file.

    Raises:
        NotebookError: The file is unreadable or too large, is not valid JSON, has no
            `cells`, has an unknown cell type, or has an nbformat older than 4.
    """
    try:
        with path.open("rb") as handle:
            content = handle.read(MAX_NOTEBOOK_BYTES + 1)
        if len(content) > MAX_NOTEBOOK_BYTES:
            raise NotebookError(f"{path} is larger than {MAX_NOTEBOOK_BYTES} bytes")
        text = content.decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise NotebookError(f"cannot read notebook {path}: {error}") from error
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as error:
        raise NotebookError(f"{path} is not valid JSON: {error}") from error
    except RecursionError as error:
        raise NotebookError(f"{path} is nested too deeply") from error
    if not isinstance(raw, dict):
        raise NotebookError(f"{path} is not a notebook: the top level must be a JSON object")

    nbformat = raw.get("nbformat")
    if isinstance(nbformat, bool) or not isinstance(nbformat, int):
        raise NotebookError(f"{path} has no integer 'nbformat' field")
    if nbformat < MIN_NBFORMAT:
        raise NotebookError(
            f"{path} uses nbformat {nbformat}; only nbformat {MIN_NBFORMAT} or newer is supported"
        )

    raw_cells = raw.get("cells")
    if not isinstance(raw_cells, list):
        raise NotebookError(f"{path} has no 'cells' list")

    metadata = raw.get("metadata", {})
    if not isinstance(metadata, dict):
        raise NotebookError(f"{path} has a 'metadata' field that is not an object")

    cells = tuple(_parse_cell(path, index, raw_cell) for index, raw_cell in enumerate(raw_cells))
    return Notebook(path=path, cells=cells, nbformat=nbformat, metadata=metadata)


def _parse_cell(path: Path, index: int, raw_cell: object) -> Cell:
    if not isinstance(raw_cell, dict):
        raise NotebookError(f"{path}: cell {index} is not an object")
    type_name = raw_cell.get("cell_type")
    cell_type = _SOURCE_TYPES.get(type_name) if isinstance(type_name, str) else None
    if cell_type is None:
        raise NotebookError(f"{path}: cell {index} has unknown cell_type {type_name!r}")
    source = raw_cell.get("source", "")
    if isinstance(source, list) and all(isinstance(part, str) for part in source):
        source = "".join(source)
    if not isinstance(source, str):
        raise NotebookError(f"{path}: cell {index} has a 'source' that is not text")
    return Cell(index=index, cell_type=cell_type, source=source)


def summarize(notebook: Notebook) -> tuple[CellSummary, ...]:
    """Describe every cell of a notebook, using the same indices as `select_cells`."""
    return tuple(_summarize_cell(cell) for cell in notebook.cells)


def _summarize_cell(cell: Cell) -> CellSummary:
    first_line = next((line.strip() for line in cell.source.splitlines() if line.strip()), "")
    is_code = cell.cell_type is CellType.CODE
    return CellSummary(
        index=cell.index,
        cell_type=cell.cell_type,
        first_line=first_line[:FIRST_LINE_LIMIT],
        calls_llm=is_code and _LLM_RE.search(cell.source) is not None,
        uses_input=is_code and _INPUT_RE.search(cell.source) is not None,
        installs=is_code and bool(prepare_source(cell.source, allow_installs=False).skipped_lines),
    )


def select_cells(notebook: Notebook, indices: Sequence[int] | None) -> tuple[Cell, ...]:
    """Pick the cells to run.

    Args:
        notebook: The parsed notebook.
        indices: Cell indices in the order to run them, or None for every code cell.

    Raises:
        NotebookError: An index does not exist or names a cell that is not a code cell.
    """
    if indices is None:
        return tuple(cell for cell in notebook.cells if cell.cell_type is CellType.CODE)
    selected: list[Cell] = []
    for index in indices:
        if not 0 <= index < len(notebook.cells):
            raise NotebookError(
                f"cell {index} does not exist; the notebook has {len(notebook.cells)} cells "
                f"(valid indices 0 to {len(notebook.cells) - 1})"
            )
        cell = notebook.cells[index]
        if cell.cell_type is not CellType.CODE:
            raise NotebookError(f"cell {index} is a {cell.cell_type.value} cell, not a code cell")
        selected.append(cell)
    return tuple(selected)


def prepare_source(source: str, *, allow_installs: bool) -> PreparedSource:
    """Replace package install lines with comments.

    A line is skipped when one of its shell command segments installs or removes packages:
    `!pip install x`, `%pip install x`, `x = !pip install y`, `!cd d && pip install z`,
    `!uv pip install`, `!apt-get install`, `%conda install`, and the same lines inside
    `%%bash`, `%%sh` and `%%script bash` cells. Read-only commands such as `!pip list`
    stay. Command segments are split on `&&`, `||`, `;` and `|` without regard for quotes.

    A skipped line becomes a comment that names the command. Inside an indented Python
    block the comment follows a `pass`; an assignment keeps its target as an empty list.
    Backslash continuation lines are replaced too. The line count never changes.

    Args:
        source: The cell source.
        allow_installs: Keep install lines so that they run.
    """
    if allow_installs:
        return PreparedSource(code=source, skipped_lines=())

    lines = source.split("\n")
    first_line = next((line.strip() for line in lines if line.strip()), "")
    shell_cell = _SHELL_CELL_MAGIC_RE.match(first_line) is not None
    skipped: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        shell = _shell_text(line.strip(), shell_cell=shell_cell)
        if shell is None:
            index += 1
            continue
        target, text = shell
        end = index
        while text.endswith(_LINE_CONTINUATION) and end + 1 < len(lines):
            end += 1
            text = f"{text.removesuffix(_LINE_CONTINUATION)} {lines[end].strip()}"
        if not _is_install(text.removesuffix(_LINE_CONTINUATION)):
            index += 1
            continue
        indent = line[: len(line) - len(line.lstrip())]
        command = " ".join(
            part.strip().removesuffix(_LINE_CONTINUATION).strip() for part in lines[index : end + 1]
        )
        lines[index] = _skip_line(line, indent, target, command, shell_cell=shell_cell)
        for continued in range(index + 1, end + 1):
            ending = _CARRIAGE_RETURN if lines[continued].endswith(_CARRIAGE_RETURN) else ""
            lines[continued] = f"{indent}{SKIP_COMMENT_PREFIX} (continued){ending}"
        skipped.append(command)
        index = end + 1
    return PreparedSource(code="\n".join(lines), skipped_lines=tuple(skipped))


def _shell_text(stripped: str, *, shell_cell: bool) -> tuple[str | None, str] | None:
    """Return `(replacement assignment, shell text)` for a shell line, or None for Python.

    The replacement assignment is `x = []` for `x = !cmd` and `y = None` for `y = %magic`,
    the values IPython would give when the command is skipped; None for other lines.
    """
    if stripped.startswith("%%"):
        return None
    assigned = _ASSIGNED_SHELL_RE.match(stripped)
    if assigned is not None:
        name, sigil, text = assigned.groups()
        value = _SHELL_RESULT_VALUE if sigil == "!" else _MAGIC_RESULT_VALUE
        return f"{name} = {value}", text.strip()
    if stripped.startswith(("!", "%")):
        return None, stripped[1:].strip()
    if shell_cell and stripped and not stripped.startswith("#"):
        return None, stripped
    return None


def _is_install(text: str) -> bool:
    # Interpolations such as `{sys.executable}` or `$(which python)` contain characters
    # that would split a command, so they are replaced by a plain word first.
    masked = _INTERPOLATION_RE.sub(_MASK, text)
    segments = _SEGMENT_SPLIT_RE.split(masked)
    return any(
        _INSTALL_COMMAND_RE.match(segment.strip().lstrip("({").strip()) for segment in segments
    )


def _skip_line(
    line: str, indent: str, target: str | None, command: str, *, shell_cell: bool
) -> str:
    comment = f"{SKIP_COMMENT_PREFIX}: {command}"
    ending = _CARRIAGE_RETURN if line.endswith(_CARRIAGE_RETURN) else ""
    if shell_cell:
        return f"{indent}{comment}{ending}"
    if target is not None:
        return f"{indent}{target}  {comment}{ending}"
    return f"{indent}pass  {comment}{ending}" if indent else f"{comment}{ending}"


def write_executed_notebook(
    notebook: Notebook, results: Sequence[CellResult], destination: Path
) -> None:
    """Write a copy of the notebook with the outputs of the executed cells.

    The copy is read from the notebook's own file, so cells, metadata and cell ids stay as
    they were. Executed code cells get `outputs` and `execution_count`; other cells keep
    what the file had. The file is written to a temporary name and then moved into place.

    Raises:
        NotebookError: The original file cannot be read again, its cell count changed, or a
            result names a cell that is not a code cell.
    """
    try:
        raw: Any = json.loads(notebook.path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NotebookError(f"cannot read notebook {notebook.path} again: {error}") from error
    raw_cells = raw.get("cells") if isinstance(raw, dict) else None
    if not isinstance(raw_cells, list) or len(raw_cells) != len(notebook.cells):
        raise NotebookError(f"{notebook.path} changed since it was loaded")
    for index, raw_cell in enumerate(raw_cells):
        try:
            current = _parse_cell(notebook.path, index, raw_cell)
        except NotebookError as error:
            raise NotebookError(f"{notebook.path} changed since it was loaded") from error
        if current != notebook.cells[index]:
            raise NotebookError(f"{notebook.path} changed since it was loaded: cell {index}")

    for result in results:
        if not 0 <= result.index < len(raw_cells):
            raise NotebookError(f"result for missing cell {result.index}")
        raw_cell = raw_cells[result.index]
        if raw_cell.get("cell_type") != CellType.CODE.value:
            raise NotebookError(f"result for cell {result.index}, which is not a code cell")
        raw_cell["outputs"] = [_output_to_nbformat(result, output) for output in result.outputs]
        raw_cell["execution_count"] = result.execution_count

    _write_json_atomically(raw, destination)


def _output_to_nbformat(result: CellResult, output: CellOutput) -> dict[str, Any]:
    if output.kind is OutputKind.STREAM:
        return {
            "output_type": "stream",
            "name": output.stream_name or "stdout",
            "text": output.text.splitlines(keepends=True),
        }
    if output.kind is OutputKind.ERROR:
        return {
            "output_type": "error",
            "ename": result.error_name or _DEFAULT_ERROR_NAME,
            "evalue": result.error_value or "",
            "traceback": output.text.split("\n"),
        }
    data = dict(output.data) if output.data else {"text/plain": output.text}
    nb_output: dict[str, Any] = {"output_type": output.kind.value, "data": data, "metadata": {}}
    if output.kind is OutputKind.RESULT:
        nb_output["execution_count"] = result.execution_count
    return nb_output


def _write_json_atomically(document: object, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=_JSON_INDENT, ensure_ascii=False)
            stream.write("\n")
        temp_path.replace(destination)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
