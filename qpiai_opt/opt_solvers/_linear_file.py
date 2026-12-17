"""Validated metadata for LP and MPS files."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

import highspy
import numpy as np

from .._numeric import LOCAL_SMALL_MATRIX_VALUE, finite_fsum
from ..opt_modeller.model import _LP_BRACKET_HEADER, _LP_DECODE_NAMES

_WINDOWS = sys.platform == "win32"
@dataclass(frozen=True)
class _SourceLinearObjective:
    costs: np.ndarray
    offset: float
    affine_constant: Fraction
    shift: int
    names: list[str]


_linear_solve_objective: ContextVar[list[_SourceLinearObjective] | None] = ContextVar(
    "_linear_solve_objective", default=None
)


def _normalize_linear_objective(costs, offset, names, lower=None, upper=None, integrality=None, *, equalities=None):
    """Give HiGHS a numerically meaningful objective while retaining source units."""

    source = _linear_solve_objective.get()
    if source is None:
        return costs, offset
    native = costs
    constant = Fraction(float(offset))
    if lower is not None and upper is not None:
        fixed = (lower == upper) & (costs != 0)
        if integrality is not None:
            fixed &= integrality < 2
        if np.any(fixed):
            native = costs.copy()
            native[fixed] = 0
            constant += sum(Fraction(float(coefficient)) * Fraction(float(value))
                            for coefficient, value in zip(costs[fixed], lower[fixed]))
    nonzero = np.abs(native[native != 0])
    if equalities is not None and len(nonzero) and nonzero.min() <= nonzero.max() * 2**-32:
        if native is costs:
            native = costs.copy()
        matrix, row_lower, row_upper = equalities
        rows = matrix.tocsr()
        for i in np.flatnonzero((row_lower == row_upper) & np.isfinite(row_lower)):
            start, stop = rows.indptr[i:i + 2]
            columns, row = rows.indices[start:stop], rows.data[start:stop]
            if len(columns) == 1 and native[columns[0]]:
                column = columns[0]
                fixed_value = Fraction(float(row_lower[i])) / Fraction(float(row[0]))
                constant += Fraction(float(native[column])) * fixed_value
                native[column] = 0.0
                continue
            if (len(columns) < 2 or np.any(integrality[columns] != 1) or np.any(row != np.trunc(row))
                    or not float(row_lower[i]).is_integer()):
                continue
            current = native[columns]
            pivot = int(np.argmax(np.abs(current)))
            multiplier = Fraction(float(current[pivot])) / int(row[pivot])
            remaining = [Fraction(float(cost)) - multiplier * int(sign) for cost, sign in zip(current, row)]
            if max(map(abs, remaining)) >= abs(current[pivot]):
                continue
            reduced = list(map(float, remaining))
            if any(Fraction(value) != exact for value, exact in zip(reduced, remaining)):
                continue
            native[columns] = reduced
            constant += multiplier * int(row_lower[i])
    largest = float(np.abs(native).max(initial=0.0))
    shift = -math.frexp(largest)[1] if 0 < largest < 0.5 else 0
    if native is costs and not shift and not offset:
        return costs, offset
    source[:] = [_SourceLinearObjective(costs, offset, constant, shift, names)]
    return np.ldexp(native, shift) if shift else native, 0.0


def _plain_model_suffix(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".lp.gz") or name.endswith(".lp"):
        return ".lp"
    if name.endswith(".mps.gz") or name.endswith(".mps"):
        return ".mps"
    raise ValueError("Model file must end in .lp, .mps, .lp.gz, or .mps.gz")


@contextmanager
def _temporary_highs_directory(source_path: Path):
    """Yield an ASCII staging directory for bindings with narrow path handling."""

    roots: list[Path | None] = [None]
    if _WINDOWS:
        candidates = [
            *source_path.absolute().parents,
            Path(sys.executable).parent,
        ]
        for environment_name in ("SystemRoot", "PUBLIC", "ProgramData"):
            value = os.environ.get(environment_name)
            if value:
                candidates.append(Path(value))
        seen = set()
        for candidate in candidates:
            candidate = candidate / "Temp" if candidate.name.lower() == "windows" else candidate
            key = str(candidate).casefold()
            if key in seen or not str(candidate).isascii() or not candidate.is_dir():
                continue
            seen.add(key)
            roots.append(candidate)

    for root in roots:
        try:
            temporary = tempfile.TemporaryDirectory(
                prefix="qpiai-opt-linear-",
                dir=root,
            )
        except OSError:
            continue
        directory = Path(temporary.name)
        if not _WINDOWS or str(directory).isascii():
            try:
                yield directory
            finally:
                temporary.cleanup()
            return
        temporary.cleanup()

    raise ValueError("Could not create a temporary compatibility file for the linear model")


@contextmanager
def _highs_readable_path(path: Path):
    """Yield a plain path that the installed HiGHS binding can open."""

    path = Path(path)
    compressed = path.name.lower().endswith(".gz")
    unicode_windows_path = _WINDOWS and not str(path).isascii()
    if not compressed and not unicode_windows_path:
        yield path
        return

    suffix = _plain_model_suffix(path)
    with _temporary_highs_directory(path) as directory:
        readable_path = directory / f"model{suffix}"
        try:
            if compressed:
                with gzip.open(path, "rb") as source, readable_path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
            else:
                shutil.copyfile(path, readable_path)
        except (EOFError, gzip.BadGzipFile, OSError) as exc:
            action = "decompress" if compressed else "prepare"
            raise ValueError(f"Could not {action} model file {path}") from exc
        yield readable_path


@dataclass(frozen=True)
class LinearFileMetadata:
    """Problem class, objective sense, and size read from a linear model file."""

    problem_class: Literal["LP", "MILP"]
    sense: Literal["MIN", "MAX"]
    file_bytes: int
    uncompressed_bytes: int
    variables: int
    integer_variables: int
    binary_variables: int
    constraints: int
    nonzeros: int
    lp_names_encoded: bool = False
    signature: str | None = None
    column_costs: tuple[float, ...] | None = None
    objective_offset: float | None = None
    objective_repaired: bool = False


_LP_OBJECTIVE_HEADER = re.compile(rb"^\s*(?:min(?:imize|imum)?|max(?:imize|imum)?)\b", re.IGNORECASE)
_LP_NEXT_SECTION = re.compile(
    rb"(?<!\S)(?:subject\s+to|such\s+that|s\.?\s*t\.?|bounds?|general(?:s)?|integer(?:s)?|"
    rb"bin(?:ary|aries)?|semi-continuous|semi|end)(?:\s|$)", re.IGNORECASE,
)
_LP_SECTION_PREFIX = re.compile(rb"(?<!\S)(?:subject|such|s\.?)(?=\s*$)", re.IGNORECASE)
_LP_OBJECTIVE_TOKEN = re.compile(rb"[+-]|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[^\s+\-:*^=<>]+|[^\s]")


def _restore_repeated_lp_costs(path, solver, lp):
    """HiGHS can read an LP while retaining only the last cost on a repeated column."""

    pieces = []
    with path.open("rb") as source:
        reading_objective = False
        pending = b""
        for line in source:
            line = line.partition(b"\\")[0].strip()
            if not line:
                continue
            if not reading_objective:
                first = _LP_OBJECTIVE_HEADER.match(line)
                if first is None:
                    return lp, False
                reading_objective = True
                line = line[first.end():]
            line = pending + line
            end = _LP_NEXT_SECTION.search(line)
            if end is not None:
                pieces.append(line[:end.start()])
                pending = b""
                break
            prefix = _LP_SECTION_PREFIX.search(line)
            pending = line[prefix.start():] + b" " if prefix is not None else b""
            pieces.append(line[:prefix.start()] if prefix is not None else line)
        if pending:
            pieces.append(pending)
    text = b" ".join(pieces)
    _, colon, content = text.partition(b":")
    text = content if colon else text
    columns = {name.encode(): index for index, name in enumerate(lp.col_names_)}
    first_value, repeated = {}, {}
    sign, magnitude = 1, None
    for match in _LP_OBJECTIVE_TOKEN.finditer(text):
        token = match.group()
        if token in (b"+", b"-"):
            magnitude = None
            sign = -1 if token == b"-" else 1
        elif token in columns:
            index = columns[token]
            value = float(sign) if magnitude is None else sign * magnitude
            if index in first_value:
                repeated.setdefault(index, [first_value[index]]).append(value)
            else:
                first_value[index] = value
            magnitude, sign = None, 1
        else:
            try:
                magnitude = float(token)
            except ValueError:
                # The native reader diagnoses non-linear and unsupported LP syntax.
                magnitude = None
    if repeated:
        previous = lp.col_cost_
        # Reconcile only recognized terms whose final occurrence agrees with the
        # native parser. A different final value means our scan was ambiguous.
        repeated = {index: values for index, values in repeated.items() if previous[index] == values[-1]}
        if not repeated:
            return lp, False
        indices = np.asarray(list(repeated), dtype=np.int32)
        coefficients = np.asarray([finite_fsum(values) for values in repeated.values()])
        if all(previous[index] == wanted for index, wanted in zip(indices, coefficients)):
            return lp, False
        if solver.changeColsCost(len(indices), indices, coefficients) != highspy.HighsStatus.kOk:
            raise ValueError("Could not preserve repeated objective terms in the LP file")
        return solver.getLp(), True
    return lp, False


def _read_highs_model(path: Path) -> tuple[highspy.Highs, highspy.HighsLp, bool]:
    """Read an LP or MPS file without converting finite costs or bounds to infinity."""

    # The compiled local runtime calls this and unpacks exactly these three values.
    solver, lp, names_encoded, _, _ = _read_sized_highs_model(path)
    if _linear_solve_objective.get() is not None:
        original_costs = np.array(lp.col_cost_, dtype=float, copy=True)
        from .local import _linear_arrays_from_highs_lp, _tighten_integral_rows

        arrays = None
        nonzero = np.abs(original_costs[original_costs != 0])
        if len(nonzero) and nonzero.max() >= 2**40 and nonzero.min() <= nonzero.max() * 2**-40:
            arrays = _linear_arrays_from_highs_lp(lp, highspy)
        domains = np.asarray([int(kind) for kind in lp.integrality_], dtype=np.int32)
        if not domains.size:
            domains = np.zeros(len(original_costs), np.int32)
        if np.any(np.isin(domains, (1, 3, 4))) and any(
            np.any(values != np.trunc(values)) for values in
            (np.asarray(lp.row_lower_), np.asarray(lp.row_upper_), np.asarray(lp.a_matrix_.value_))
        ):
            if arrays is None:
                arrays = _linear_arrays_from_highs_lp(lp, highspy)
            matrix = arrays.matrix
            _tighten_integral_rows(arrays)
            if arrays.matrix is not matrix:
                lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
                lp.a_matrix_.start_ = arrays.matrix.indptr
                lp.a_matrix_.index_ = arrays.matrix.indices
                lp.a_matrix_.value_ = arrays.matrix.data
                lp.row_lower_ = arrays.row_lower
                lp.row_upper_ = arrays.row_upper
                if solver.passModel(lp) != highspy.HighsStatus.kOk:
                    raise RuntimeError("HiGHS could not apply integer constraint normalization")
            else:
                rows = np.flatnonzero((arrays.row_lower != lp.row_lower_) | (arrays.row_upper != lp.row_upper_)).astype(np.int32)
                if len(rows):
                    if solver.changeRowsBounds(len(rows), rows, arrays.row_lower[rows], arrays.row_upper[rows]) != highspy.HighsStatus.kOk:
                        raise RuntimeError("HiGHS could not tighten integer constraint bounds")
                    lp.row_lower_ = arrays.row_lower
                    lp.row_upper_ = arrays.row_upper
        costs, offset = _normalize_linear_objective(
            original_costs, lp.offset_, list(lp.col_names_), np.asarray(lp.col_lower_), np.asarray(lp.col_upper_),
            domains, equalities=None if arrays is None else (arrays.matrix, arrays.row_lower, arrays.row_upper),
        )
        if costs is not original_costs:
            columns = np.arange(len(costs), dtype=np.int32)
            if solver.changeColsCost(len(costs), columns, costs) != highspy.HighsStatus.kOk:
                raise RuntimeError("HiGHS could not normalize the objective coefficients")
            lp.col_cost_ = costs.tolist()
        if offset != lp.offset_ and solver.changeObjectiveOffset(offset) != highspy.HighsStatus.kOk:
            raise RuntimeError("HiGHS could not separate the objective offset from the model")
        lp.offset_ = offset
    return solver, lp, names_encoded


def _read_sized_highs_model(path: Path) -> tuple[highspy.Highs, highspy.HighsLp, bool, int, bool]:
    """Read a model as ``_read_highs_model`` does, also returning the size in bytes of the
    plain (decompressed) model text."""

    path = Path(path)
    with _highs_readable_path(path) as readable_path:
        names_encoded = False
        if readable_path.suffix.lower() == ".lp":
            with readable_path.open("rb") as source:
                header = _LP_BRACKET_HEADER.encode()
                while line := source.readline(1000):
                    stripped = line.strip()
                    if stripped == header:
                        names_encoded = True
                        break
                    if stripped and not stripped.startswith(b"\\"):
                        break
                    while len(line) == 1000 and not line.endswith(b"\n"):
                        line = source.readline(1000)
        solver = highspy.Highs()
        solver.setOptionValue("output_flag", False)
        solver.setOptionValue("small_matrix_value", LOCAL_SMALL_MATRIX_VALUE)
        solver.setOptionValue("infinite_bound", math.inf)
        solver.setOptionValue("infinite_cost", math.inf)
        if solver.readModel(str(readable_path)) != highspy.HighsStatus.kOk:
            raise ValueError(
                f"HiGHS could not read model file {path} without changing its numeric matrix"
            )
        if any(solver.getModel().hessian_.value_):
            # Model files are LP or MILP models here; reading only the linear part would
            # report a different objective than the file states.
            raise ValueError(
                f"Model file {path} has a quadratic objective; LP and MPS files are read as LP or "
                "MILP models, so build the quadratic objective with qpiai_opt.opt_modeller to "
                "solve it as a QP"
            )
        lp, repaired = solver.getLp(), False
        if readable_path.suffix.lower() == ".lp":
            lp, repaired = _restore_repeated_lp_costs(readable_path, solver, lp)
        if names_encoded:
            lp.col_names_ = [name.translate(_LP_DECODE_NAMES) for name in lp.col_names_]
            lp.row_names_ = [name.translate(_LP_DECODE_NAMES) for name in lp.row_names_]
        return solver, lp, names_encoded, readable_path.stat().st_size, repaired


def _linear_signature(solver: highspy.Highs, lp: highspy.HighsLp) -> str:
    """Fingerprint the parsed model independently of text layout and row/column order."""

    digest = hashlib.sha256()

    def add(record):
        digest.update(json.dumps(record, ensure_ascii=True, separators=(",", ":")).encode("ascii"))
        digest.update(b"\n")

    columns = lp.col_names_ or [f"x[{i}]" for i in range(lp.num_col_)]
    rows = lp.row_names_ or [f"c[{i}]" for i in range(lp.num_row_)]
    integrality = lp.integrality_ or [highspy.HighsVarType.kContinuous] * lp.num_col_
    add((int(lp.sense_), lp.offset_ + 0.0, lp.num_col_, lp.num_row_))
    for col in sorted(zip(columns, lp.col_cost_, lp.col_lower_, lp.col_upper_, integrality)):
        name, cost, lower, upper, domain = col
        add((name, cost + 0.0, lower + 0.0, upper + 0.0, int(domain)))

    if solver.ensureRowwise() != highspy.HighsStatus.kOk:
        raise RuntimeError("HiGHS could not prepare the linear model for source verification")
    matrix = solver.getLp().a_matrix_
    starts, indices, coefficients = matrix.start_, matrix.index_, matrix.value_
    lower, upper = lp.row_lower_, lp.row_upper_
    for i in sorted(range(len(rows)), key=rows.__getitem__):
        terms = sorted((columns[indices[j]], coefficients[j] + 0.0) for j in range(starts[i], starts[i + 1]))
        add((rows[i], lower[i] + 0.0, upper[i] + 0.0, terms))
    return digest.hexdigest()


def read_linear_file_metadata(path: Path, *, verify_source: bool = False) -> LinearFileMetadata:
    """Read trustworthy classification and objective metadata through HiGHS."""

    path = Path(path)
    solver, lp, names_encoded, uncompressed_bytes, repaired = _read_sized_highs_model(path)
    integer_types = {
        highspy.HighsVarType.kInteger,
        highspy.HighsVarType.kSemiInteger,
        highspy.HighsVarType.kImplicitInteger,
    }
    return LinearFileMetadata(
        problem_class="MILP" if any(kind != highspy.HighsVarType.kContinuous for kind in lp.integrality_) else "LP",
        sense="MAX" if lp.sense_ == highspy.ObjSense.kMaximize else "MIN",
        file_bytes=path.stat().st_size,
        uncompressed_bytes=uncompressed_bytes,
        variables=int(lp.num_col_),
        integer_variables=sum(kind in integer_types for kind in lp.integrality_),
        binary_variables=sum(
            kind == highspy.HighsVarType.kInteger and lower == 0 and upper == 1
            for kind, lower, upper in zip(lp.integrality_, lp.col_lower_, lp.col_upper_)
        ),
        constraints=int(lp.num_row_),
        nonzeros=len(lp.a_matrix_.value_),
        lp_names_encoded=names_encoded,
        signature=_linear_signature(solver, lp) if verify_source else None,
        column_costs=tuple(lp.col_cost_) if verify_source else None,
        objective_offset=float(lp.offset_) if verify_source else None,
        objective_repaired=repaired,
    )
