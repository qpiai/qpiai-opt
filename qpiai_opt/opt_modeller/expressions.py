"""Validated polynomial expressions over optimization variables."""

import copyreg
import math
import numbers
from collections.abc import Mapping
from copy import copy, deepcopy
from fractions import Fraction

import numpy as np

from .._numeric import finite_fsum, finite_sum_products, fsum_by_key, is_finite_real
from .utils.exceptions import InvalidExpressionError, NonlinearExpressionError
from .variables import Variable

_MAX_TERM_FACTORS = 100_000
_MAX_MULTIPLICATION_WORK = 100_000
_EMPTY_COEFFICIENTS = np.empty(0, dtype=np.float64)
_EMPTY_INDICES = np.empty((0, 2), dtype=np.int64)
_EMPTY_COEFFICIENTS.setflags(write=False)
_EMPTY_INDICES.setflags(write=False)


def _factor_key(factor):
    return factor.name, factor.var_type, id(factor)


def _canonical_factors(factors):
    """Return the canonical factor tuple that ``Term`` would store for ``factors``."""

    if len(factors) == 2:
        first, second = factors
        if first.var_type == "BINARY" and second.var_type == "BINARY":
            if first is second:
                return (first,)
            return (first, second) if _factor_key(first) < _factor_key(second) else (second, first)
    elif len(factors) < 2:
        return tuple(factors)
    return Term(1.0, factors).variables


def _is_real(value):
    kind = type(value)
    if kind is float or kind is int:
        return True
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _finite_float(value, description):
    if type(value) is float and math.isfinite(value):
        return value
    if not _is_real(value):
        raise InvalidExpressionError(f"{description} must be a real number, got {value!r}")
    try:
        normalized = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise InvalidExpressionError(f"{description} must be a finite real number") from exc
    if normalized == 0.0 and value != 0:
        raise InvalidExpressionError(f"{description} is not representable as binary64")
    if not math.isfinite(normalized):
        raise InvalidExpressionError(f"{description} must be finite, got {value!r}")
    return normalized


def _finite_exact(value, description):
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise InvalidExpressionError(f"{description} overflowed; rescale the expression") from exc
    if not math.isfinite(normalized):
        raise InvalidExpressionError(f"{description} overflowed; rescale the expression")
    if normalized == 0.0 and value:
        raise InvalidExpressionError(f"{description} underflowed; rescale the expression")
    return normalized


def _finite_product(left, right, description):
    result = left * right
    if not math.isfinite(result):
        raise InvalidExpressionError(f"{description} overflowed; rescale the expression")
    if result == 0.0 and left != 0.0 and right != 0.0:
        raise InvalidExpressionError(f"{description} underflowed; rescale the expression")
    return result


def _finite_quotient(dividend, divisor, description):
    result = dividend / divisor
    if not math.isfinite(result):
        raise InvalidExpressionError(f"{description} overflowed; rescale the expression")
    if result == 0.0 and dividend != 0.0:
        raise InvalidExpressionError(f"{description} underflowed; rescale the expression")
    return result


def _exact_contribution_sum(values):
    return sum(map(Fraction.from_float, values), Fraction())


def _float_contributions(value, description):
    """Keep the rounding residual of an exact polynomial coefficient."""

    parts = [_finite_exact(value, description)]
    remaining = value - Fraction.from_float(parts[0])
    while abs(remaining) >= math.ulp(0.0):
        part = _finite_exact(remaining, description)
        parts.append(part)
        remaining -= Fraction.from_float(part)
    return parts


def _scale_contributions(values, scalar, description, *, divide=False):
    if len(values) == 1:
        operation = _finite_quotient if divide else _finite_product
        return (operation(values[0], scalar, description),)
    exact = _exact_contribution_sum(values)
    scalar = Fraction.from_float(scalar)
    return _float_contributions(exact / scalar if divide else exact * scalar, description)


class Term:
    """A coefficient multiplied by zero or more decision variables."""

    __slots__ = ("_coefficient", "_coefficient_contributions", "_variables")

    def __init__(self, coefficient, variables):
        normalized = _finite_float(coefficient, "Coefficient")
        if type(variables) in (tuple, list) and len(variables) == 1:
            (variable,) = variables
            if isinstance(variable, Variable):
                self._coefficient = normalized
                self._coefficient_contributions = (normalized,)
                self._variables = (variable,)
                return
        try:
            raw_factors = iter(variables)
        except TypeError as exc:
            raise InvalidExpressionError("Term variables must be an iterable") from exc

        # Track only canonical factors so repeated binary and spin powers do
        # not consume memory proportional to the number of occurrences.
        binary_factors = {}
        spin_factors = {}
        other_factors = []
        for variable in raw_factors:
            if not isinstance(variable, Variable):
                raise InvalidExpressionError("Every term factor must be a decision variable")
            identity = id(variable)
            if variable.var_type == "BINARY":
                binary_factors.setdefault(identity, variable)
            elif variable.var_type == "SPIN":
                if identity in spin_factors:
                    del spin_factors[identity]
                else:
                    spin_factors[identity] = variable
            else:
                other_factors.append(variable)
            if len(other_factors) + len(binary_factors) + len(spin_factors) > _MAX_TERM_FACTORS:
                raise InvalidExpressionError(
                    "A polynomial term may not retain more than "
                    f"{_MAX_TERM_FACTORS:,} canonical factors"
                )
        factors = tuple(
            sorted(
                (*binary_factors.values(), *spin_factors.values(), *other_factors),
                key=_factor_key,
            )
        )
        self._coefficient = normalized
        self._coefficient_contributions = (normalized,)
        self._variables = factors

    @classmethod
    def _from_canonical(cls, coefficient, variables):
        """Build a term from a finite float and an already canonical factor tuple."""

        term = cls.__new__(cls)
        term._coefficient = coefficient
        term._coefficient_contributions = (coefficient,)
        term._variables = variables
        return term

    def __deepcopy__(self, memo):
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        clone._coefficient = self._coefficient
        clone._coefficient_contributions = self._coefficient_contributions
        clone._variables = tuple(deepcopy(variable, memo) for variable in self._variables)
        # A subclass may keep its own state in further slots or an instance dictionary.
        for name in copyreg._slotnames(type(self)):
            if name not in Term.__slots__ and hasattr(self, name):
                setattr(clone, name, deepcopy(getattr(self, name), memo))
        if hasattr(self, "__dict__"):
            clone.__dict__.update(deepcopy(self.__dict__, memo))
        return clone

    @classmethod
    def _from_contributions(cls, contributions, variables):
        normalized = tuple(
            value
            for contribution in contributions
            if (value := _finite_float(contribution, "Coefficient")) != 0.0
        )
        if len(normalized) == 1:
            coefficient = normalized[0]
        else:
            try:
                coefficient = finite_fsum(normalized)
            except OverflowError as exc:
                raise InvalidExpressionError(
                    "Expression coefficient aggregation overflowed; rescale the expression"
                ) from exc
        term = cls(coefficient, variables)
        term._coefficient_contributions = normalized or (0.0,)
        return term

    def _scaled(self, factor):
        if len(self._coefficient_contributions) > 1:
            return type(self)._from_contributions(
                _scale_contributions(self._coefficient_contributions, factor, "Term coefficient scaling"),
                self.variables,
            )
        coefficient = _finite_product(self.coefficient, factor, "Term coefficient scaling")
        if type(self) is Term:
            # Stored factors are canonical, so canonicalizing them again is the identity.
            return Term._from_canonical(coefficient, self._variables)
        return type(self)(coefficient, self.variables)

    def _divided(self, divisor):
        if len(self._coefficient_contributions) > 1:
            return type(self)._from_contributions(
                _scale_contributions(self._coefficient_contributions, divisor,
                                     "Term coefficient division", divide=True),
                self.variables,
            )
        return type(self)(
            _finite_quotient(self.coefficient, divisor, "Term coefficient division"),
            self.variables,
        )

    @property
    def coefficient(self):
        """Return the finite scalar coefficient."""

        return self._coefficient

    @property
    def variables(self):
        """Return the ordered variable factors."""

        return self._variables


class Expression:
    """A polynomial expression over SDK variables.

    Binary linear and quadratic expressions use compact NumPy arrays. Higher
    order or non-binary expressions retain symbolic terms until conversion.
    """

    def __init__(self, terms=None, constant=0.0):
        self.constant = constant
        try:
            self._terms = list(terms) if terms is not None else []
        except TypeError as exc:
            raise InvalidExpressionError("Expression terms must be an iterable") from exc
        self._normalize_symbolic_terms()
        self._refresh_vectorized_storage()

    @classmethod
    def from_terms(cls, terms, constant=0.0):
        """Build an expression from ``Term`` objects and a constant."""

        return cls(terms=terms, constant=constant)

    @classmethod
    def _from_vectorized(
        cls,
        coeffs,
        var_indices,
        constant=0.0,
        terms=None,
        variables=None,
        constant_contributions=None,
    ):
        coeffs = np.asarray(coeffs, dtype=np.float64)
        indices = np.asarray(var_indices, dtype=np.int64)
        if coeffs.ndim != 1:
            raise InvalidExpressionError("Vectorized coefficients must be one-dimensional")
        if indices.shape != (len(coeffs), 2):
            raise InvalidExpressionError(
                f"Vectorized indices must have shape ({len(coeffs)}, 2), got {indices.shape}"
            )
        if coeffs.size and not np.all(np.isfinite(coeffs)):
            raise InvalidExpressionError("Coefficients must be finite")
        if np.any(indices < -1):
            raise InvalidExpressionError("Variable indices cannot be less than -1")

        instance = cls(constant=constant)
        if constant_contributions is not None:
            instance._set_constant_contributions(constant_contributions)
        nonzero = coeffs != 0.0
        coeffs = coeffs[nonzero]
        indices = indices[nonzero]
        coeffs.setflags(write=False)
        indices.setflags(write=False)
        instance._terms = None if terms is None else list(terms)
        instance._set_storage(arrays=(coeffs, indices), variables=dict(variables or {}))
        return instance

    @classmethod
    def _from_term(cls, term):
        """Return ``Expression(terms=[term])`` for one canonical term with factors."""

        if type(term) is not Term or not term._variables or term._coefficient == 0.0:
            return cls(terms=[term])
        instance = cls.__new__(cls)
        instance._constant = 0.0
        instance._constant_contributions = (0.0,)
        instance._terms = [term]
        instance._set_storage()
        return instance

    @classmethod
    def _from_binary_product(cls, term, coefficient, first, second, variables):
        """Wrap one binary variable product, keeping its row as given without NumPy work."""

        instance = cls.__new__(cls)
        instance._constant = 0.0
        instance._constant_contributions = (0.0,)
        instance._terms = [term]
        instance._set_storage(
            entries=[(coefficient, first, second)] if coefficient != 0.0 else [],
            variables=variables,
            vectorizable=True,
        )
        return instance

    @classmethod
    def _vectorized_sum(cls, expressions, constant_contributions):
        """Concatenate binary quadratic expressions in order, as one vectorized expression."""

        coefficient_chunks = []
        index_chunks = []
        coefficients = []
        rows = []
        variables = {}

        def flush():
            if coefficients:
                coefficient_chunks.append(np.array(coefficients, dtype=np.float64))
                index_chunks.append(np.array(rows, dtype=np.int64))
                coefficients.clear()
                rows.clear()

        for expression in expressions:
            arrays = expression._array_storage
            if arrays is None:
                for coefficient, first, second in expression._entries():
                    coefficients.append(coefficient)
                    rows.append((first, second))
            else:
                flush()
                coefficient_chunks.append(arrays[0])
                index_chunks.append(arrays[1])
            variables.update(expression._variables)
        flush()
        return cls._from_vectorized(
            np.concatenate(coefficient_chunks) if coefficient_chunks else _EMPTY_COEFFICIENTS,
            np.concatenate(index_chunks, axis=0) if index_chunks else _EMPTY_INDICES,
            constant_contributions=constant_contributions,
            variables=variables,
        )

    def _normalize_symbolic_terms(self):
        grouped = {}
        constant_contributions = list(self._constant_contributions)
        for raw_term in self._terms:
            term = raw_term
            if type(term) is Term:
                # A Term is already canonical, so it is its own normalized form.
                coefficient = term._coefficient
                contributions = term._coefficient_contributions
                canonical_variables = term._variables
            else:
                if not hasattr(term, "coefficient") or not hasattr(term, "variables"):
                    raise InvalidExpressionError("terms must contain Term-compatible objects")
                coefficient = _finite_float(term.coefficient, "Coefficient")
                contributions = getattr(term, "_coefficient_contributions", (coefficient,))
                variables = list(term.variables)
                if any(not isinstance(variable, Variable) for variable in variables):
                    raise InvalidExpressionError("Every term factor must be a decision variable")
                if coefficient == 0.0:
                    continue
                canonical_variables = Term(coefficient, variables).variables if variables else ()
                term = None
            if coefficient == 0.0:
                continue
            if not canonical_variables:
                constant_contributions.extend(contributions)
                continue
            # Factors are ordered by name when a term is built, and names can change later,
            # so a monomial is identified by its factors regardless of their order.
            key = tuple(sorted(map(id, canonical_variables)))
            group = grouped.get(key)
            if group is None:
                grouped[key] = [canonical_variables, list(contributions), term]
            else:
                group[1].extend(contributions)
                group[2] = None

        normalized = []
        for variables, coefficients, source in grouped.values():
            # A lone canonical Term already holds the aggregate of its contributions.
            term = source if source is not None else Term._from_contributions(coefficients, variables)
            if term.coefficient != 0.0:
                normalized.append(term)
        self._terms = normalized
        self._set_constant_contributions(constant_contributions)

    def _set_constant_contributions(self, values):
        normalized = tuple(
            value
            for contribution in values
            if (value := _finite_float(contribution, "Constant")) != 0.0
        )
        if len(normalized) == 1:
            total = normalized[0]
        else:
            try:
                total = finite_fsum(normalized)
            except OverflowError as exc:
                raise InvalidExpressionError(
                    "Expression constant aggregation overflowed; rescale the expression"
                ) from exc
        self._constant_contributions = normalized or (0.0,)
        self._constant = total

    @staticmethod
    def _binary_term_indices(term):
        indices = []
        for variable in term.variables:
            if variable.index is None or variable.var_type != "BINARY":
                return None
            indices.append(int(variable.index))
        return sorted(set(indices))

    @classmethod
    def _term_degree(cls, term):
        binary_indices = cls._binary_term_indices(term)
        return len(binary_indices) if binary_indices is not None else len(term.variables)

    def _can_vectorize(self):
        if self._terms is None:
            return True
        if self._vectorizable is None:
            self._vectorizable = all(
                (indices := self._binary_term_indices(term)) is not None and len(indices) <= 2
                for term in self._terms
            )
        return self._vectorizable

    # Binary quadratic storage is derived from the terms on first use: one row per
    # coefficient contribution, ``-1`` for an absent factor.
    def _set_storage(self, *, arrays=None, entries=None, variables=None, vectorizable=None):
        self._array_storage = arrays
        self._entry_storage = entries
        self._variable_storage = variables
        self._vectorizable = vectorizable
        # True when _terms is only a cached view of the arrays.
        self._terms_from_arrays = False

    def __deepcopy__(self, memo):
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        state = dict(self.__dict__)
        if state["_terms_from_arrays"]:
            state.update(_terms=None, _terms_from_arrays=False, _vectorizable=None)
        clone.__dict__.update(deepcopy(state, memo))
        clone._restore_vector_indices()
        # A subclass may keep its own state in slots.
        for name in copyreg._slotnames(type(self)):
            if hasattr(self, name):
                setattr(clone, name, deepcopy(getattr(self, name), memo))
        return clone

    def __setstate__(self, state):
        if isinstance(state, tuple):
            # Pickled with a subclass's slot values alongside the instance dictionary.
            state, slots = state
            for name, value in (slots or {}).items():
                setattr(self, name, value)
        if "_coeffs" in state:
            # Restore an expression pickled before binary storage became lazy.
            state = dict(state)
            arrays = (state.pop("_coeffs"), state.pop("_var_indices"))
            variables = state.pop("_variables")
            self.__dict__.update(state)
            self._set_storage(arrays=arrays, variables=variables)
        else:
            self.__dict__.update(state)
        self._restore_vector_indices()

    def _restore_vector_indices(self):
        variables = self._variable_storage
        if not variables:
            return
        indices = {old: variable.index for old, variable in variables.items()}
        if all(old == new for old, new in indices.items()):
            return
        indices[-1] = -1
        if self._entry_storage is not None:
            self._entry_storage = [(cost, indices[first], indices[second])
                                   for cost, first, second in self._entry_storage]
        if self._array_storage is not None:
            coefficients, previous = self._array_storage
            current = np.fromiter((indices[index] for index in previous.flat), np.int64,
                                  previous.size).reshape(previous.shape)
            self._array_storage = coefficients, current
        self._variable_storage = {variable.index: variable for variable in variables.values()}

    def _refresh_vectorized_storage(self):
        if self._terms is None:
            return
        self._set_storage()

    def _entries(self):
        if self._entry_storage is None:
            entries = []
            if self._terms and self._can_vectorize():
                for term in self._terms:
                    indices = self._binary_term_indices(term)
                    second = indices[1] if len(indices) == 2 else -1
                    entries.extend(
                        (coefficient, indices[0], second)
                        for coefficient in term._coefficient_contributions
                        if coefficient != 0.0
                    )
            self._entry_storage = entries
        return self._entry_storage

    def _arrays(self):
        if self._array_storage is None:
            entries = self._entries()
            if entries:
                coeffs = np.array([entry[0] for entry in entries], dtype=np.float64)
                indices = np.array([entry[1:] for entry in entries], dtype=np.int64)
                coeffs.setflags(write=False)
                indices.setflags(write=False)
                self._array_storage = (coeffs, indices)
            else:
                self._array_storage = (_EMPTY_COEFFICIENTS, _EMPTY_INDICES)
        return self._array_storage

    @property
    def _coeffs(self):
        return self._arrays()[0]

    @property
    def _var_indices(self):
        return self._arrays()[1]

    @property
    def _variables(self):
        if self._variable_storage is None:
            self._variable_storage = {
                variable.index: variable
                for term in self._terms
                for variable in term.variables
                if variable.index is not None
            }
        return self._variable_storage

    def to_binary_quadratic_arrays(self):
        """Return detached coefficient/index arrays and the constant.

        Indices identify variables by ``Variable.index``; -1 denotes an absent
        factor. Only binary expressions of degree at most two are representable.
        """

        if not self._can_vectorize():
            raise InvalidExpressionError(
                "Binary quadratic arrays are unavailable for higher-order or nonbinary "
                "expressions; use to_terms() and .constant"
            )
        return self._coeffs.copy(), self._var_indices.copy(), self.constant

    def to_terms(self):
        """Return a copy of the expression's symbolic terms."""

        if self._terms is None:
            variables_by_index = self._variables
            terms = []
            for coefficient, indices in zip(self._coeffs.tolist(), self._var_indices.tolist()):
                variables = []
                for index in indices:
                    if index < 0:
                        continue
                    variable = variables_by_index.get(index)
                    if variable is None:
                        raise InvalidExpressionError(
                            f"Binary variable identity {int(index)} is no longer available"
                        )
                    variables.append(variable)
                if len(variables) == 1 and variables[0].var_type == "BINARY":
                    terms.append(Term._from_canonical(coefficient, (variables[0],)))
                elif (
                    len(variables) == 2
                    and variables[0] is not variables[1]
                    and variables[0].var_type == "BINARY"
                    and variables[1].var_type == "BINARY"
                ):
                    terms.append(
                        Term._from_canonical(coefficient, tuple(sorted(variables, key=_factor_key)))
                    )
                else:
                    terms.append(Term(coefficient, variables))
            self._terms = terms
            self._vectorizable = True
            self._terms_from_arrays = True
        return list(self._terms)

    def _grouped_terms(self):
        terms = self.to_terms()
        if len(terms) == 1 and type(terms[0]) is Term:
            return terms if terms[0].coefficient != 0.0 else []
        grouped = {}
        for term in terms:
            key = tuple(sorted(map(id, term.variables)))
            group = grouped.get(key)
            if group is None:
                grouped[key] = [term.variables, list(term._coefficient_contributions), term]
            else:
                group[1].extend(term._coefficient_contributions)
                group[2] = None
        terms = []
        for variables, contributions, source in grouped.values():
            term = (
                source
                if source is not None and type(source) is Term
                else Term._from_contributions(contributions, variables)
            )
            if term.coefficient != 0.0:
                terms.append(term)
        return terms

    def degree(self, raise_on_higher_order=False):
        """Return the polynomial degree."""

        if not isinstance(raise_on_higher_order, bool):
            raise TypeError("raise_on_higher_order must be a boolean")
        max_degree = 0
        if self._terms is not None and not self._terms_from_arrays:
            max_degree = max((self._term_degree(term) for term in self._terms), default=0)
        elif self._var_indices.size:
            # Rows are contributions, so a product counts only while its contributions do not
            # cancel; x*x is x for a binary.
            factors = np.sort(self._var_indices, axis=1)
            factors[factors[:, 0] == factors[:, 1], 0] = -1
            degrees = (factors >= 0).sum(axis=1)
            for degree in (2, 1):
                rows = degrees == degree
                if not rows.any():
                    continue
                keys, inverse = np.unique(factors[rows], axis=0, return_inverse=True)
                inverse = inverse.reshape(-1)
                coefficients = self._coeffs[rows]
                sums = np.zeros(len(keys))
                magnitudes = np.zeros(len(keys))
                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    np.add.at(sums, inverse, coefficients)
                    np.add.at(magnitudes, inverse, np.abs(coefficients))
                    bound = 2 * np.bincount(inverse) * np.finfo(np.float64).eps * magnitudes
                # Resolve cancellation and overflow with the accurate grouped sum.
                unsure = ~np.isfinite(sums) | ~np.isfinite(bound) | (np.abs(sums) <= bound)
                nonzero = (~unsure).any()
                if not nonzero:
                    ambiguous = unsure[inverse]
                    try:
                        nonzero = any(fsum_by_key(zip(inverse[ambiguous].tolist(), coefficients[ambiguous].tolist())).values())
                    except OverflowError:
                        # A coefficient outside binary64 is still nonzero. Compilation
                        # validates its magnitude after the problem has been classified.
                        nonzero = True
                if nonzero:
                    max_degree = degree
                    break

        if raise_on_higher_order and max_degree > 2:
            raise NonlinearExpressionError(
                f"Polynomial degree {max_degree} exceeds the quadratic limit"
            )
        return max_degree

    def __add__(self, other):
        if _is_real(other):
            scalar = _finite_float(other, "Expression addend")
            constant_contributions = (*self._constant_contributions, scalar)
            return (
                Expression._from_vectorized(
                    self._coeffs.copy(),
                    self._var_indices.copy(),
                    constant_contributions=constant_contributions,
                    terms=None if self._terms_from_arrays else self._terms,
                    variables=self._variables,
                )
                if self._can_vectorize()
                else self._symbolic_with_constants(self.to_terms(), constant_contributions)
            )
        if isinstance(other, Variable):
            other = other._to_expression()
        if isinstance(other, Expression):
            constant_contributions = (
                *self._constant_contributions,
                *other._constant_contributions,
            )
            if self._can_vectorize() and other._can_vectorize():
                return Expression._vectorized_sum((self, other), constant_contributions)
            return self._symbolic_with_constants(
                self.to_terms() + other.to_terms(),
                constant_contributions,
            )
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        result = (
            other * -1
            if isinstance(other, (Variable, Expression)) or _is_real(other)
            else NotImplemented
        )
        if result is NotImplemented:
            return NotImplemented
        return self + result

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if _is_real(other):
            factor = _finite_float(other, "Expression multiplier")
            if factor == -1.0:
                if self._can_vectorize():
                    return self._from_vectorized(
                        -self._coeffs, self._var_indices, variables=self._variables,
                        constant_contributions=(-value for value in self._constant_contributions),
                    )
                return self._symbolic_with_constants(
                    [Term._from_contributions((-v for v in term._coefficient_contributions), term.variables)
                     for term in self.to_terms()],
                    (-value for value in self._constant_contributions),
                )
            return self._symbolic_with_constants(
                [term._scaled(factor) for term in self._grouped_terms()],
                _scale_contributions(self._constant_contributions, factor, "Expression constant scaling"),
            )
        if isinstance(other, Variable):
            left_terms = self._grouped_terms()
            if len(left_terms) == 1 and not self.constant:
                # Same result as multiplying by the variable's unit monomial expression.
                left = left_terms[0]
                if 2 + len(left.variables) > _MAX_MULTIPLICATION_WORK:
                    raise InvalidExpressionError(
                        "Expression multiplication would require too much intermediate work; "
                        "build the polynomial from explicit terms instead"
                    )
                return Expression._from_term(Term._from_contributions(
                    left._coefficient_contributions, (*left.variables, other),
                ))
            other = other._to_expression()
        if isinstance(other, Expression):
            left_terms = self._grouped_terms()
            right_terms = other._grouped_terms()
            left_constant = self.constant
            right_constant = other.constant
            if not right_terms and len(other._constant_contributions) == 1:
                return self * right_constant
            if not left_terms and len(self._constant_contributions) == 1:
                return other * left_constant
            if (
                len(left_terms) == 1
                and len(right_terms) == 1
                and not left_constant
                and not right_constant
            ):
                # A monomial product has one contribution, so no grouping is needed.
                left, right = left_terms[0], right_terms[0]
                if 1 + len(left.variables) + len(right.variables) > _MAX_MULTIPLICATION_WORK:
                    raise InvalidExpressionError(
                        "Expression multiplication would require too much intermediate work; "
                        "build the polynomial from explicit terms instead"
                    )
                if len(left._coefficient_contributions) == len(right._coefficient_contributions) == 1:
                    coefficient = _finite_product(
                        left.coefficient, right.coefficient, "Expression coefficient multiplication"
                    )
                    return Expression._from_term(Term(coefficient, left.variables + right.variables))
            left_count = len(left_terms)
            right_count = len(right_terms)
            left_factors = sum(len(term.variables) for term in left_terms)
            right_factors = sum(len(term.variables) for term in right_terms)
            projected_work = (
                left_count * right_count + right_count * left_factors + left_count * right_factors
            )
            if right_constant:
                projected_work += left_count + left_factors
            if left_constant:
                projected_work += right_count + right_factors
            if projected_work > _MAX_MULTIPLICATION_WORK:
                raise InvalidExpressionError(
                    "Expression multiplication would require too much intermediate work; "
                    "build the polynomial from explicit terms instead"
                )
            grouped_products = {}

            def add_product(variables, left, right):
                canonical_variables = _canonical_factors(variables)
                key = tuple(id(variable) for variable in canonical_variables)
                if key not in grouped_products:
                    grouped_products[key] = [canonical_variables, []]
                grouped_products[key][1].append((left, right))

            add_product((), self._constant_contributions, other._constant_contributions)
            for left in left_terms:
                for right in right_terms:
                    add_product(
                        left.variables + right.variables,
                        left._coefficient_contributions,
                        right._coefficient_contributions,
                    )
                if right_constant:
                    add_product(left.variables, left._coefficient_contributions, other._constant_contributions)
            if left_constant:
                for right in right_terms:
                    add_product(right.variables, self._constant_contributions, right._coefficient_contributions)

            result_terms = []
            result_constant = (0.0,)
            description = "Expression coefficient multiplication"
            for variables, products in grouped_products.values():
                if len(products) == 1 and len(products[0][0]) == len(products[0][1]) == 1:
                    left, right = products[0]
                    coefficients = (_finite_product(left[0], right[0], description),)
                else:
                    value = sum(
                        (_exact_contribution_sum(left) * _exact_contribution_sum(right)
                         for left, right in products),
                        Fraction(),
                    )
                    coefficients = _float_contributions(value, description)
                if not coefficients[0]:
                    continue
                if variables:
                    term = Term._from_canonical(coefficients[0], variables)
                    term._coefficient_contributions = tuple(coefficients)
                    result_terms.append(term)
                else:
                    result_constant = coefficients
            return self._symbolic_with_constants(result_terms, result_constant)
        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if not _is_real(other):
            raise InvalidExpressionError(
                "Polynomial expressions can only be divided by a finite real scalar"
            )
        try:
            divisor = float(other)
        except (OverflowError, TypeError, ValueError) as exc:
            raise InvalidExpressionError("Expression divisor must be a finite real scalar") from exc
        if divisor == 0.0:
            raise ZeroDivisionError("division by zero")
        if not math.isfinite(divisor):
            raise InvalidExpressionError("Expression divisor must be finite")
        return self._symbolic_with_constants(
            [term._divided(divisor) for term in self._grouped_terms()],
            _scale_contributions(self._constant_contributions, divisor,
                                 "Expression constant division", divide=True),
        )

    def __rtruediv__(self, other):
        raise InvalidExpressionError(
            "Division by a polynomial expression is not supported; use a finite scalar divisor"
        )

    def __neg__(self):
        return self * -1.0

    def __pos__(self):
        return self

    @classmethod
    def _symbolic_with_constants(cls, terms, constant_contributions):
        explicit_constants = tuple(constant_contributions)
        result = cls(terms=terms)
        result._set_constant_contributions((*explicit_constants, *result._constant_contributions))
        return result

    def __pow__(self, power):
        if (
            not isinstance(power, numbers.Integral)
            or isinstance(power, (bool, np.bool_))
            or power < 0
        ):
            raise InvalidExpressionError(f"Invalid power {power!r}. Use a non-negative integer.")
        power = int(power)
        if power == 0:
            return Expression(constant=1.0)
        if power == 1:
            return self
        result = Expression(constant=1.0)
        factor = self
        while power:
            if power & 1:
                result = result * factor
            power >>= 1
            if power:
                factor = factor * factor
        return result

    def __rpow__(self, base):
        raise InvalidExpressionError(
            "Expression-valued exponents are not supported. Polynomial powers place the "
            "non-negative integer on the right, for example (x + y) ** 2."
        )

    def __le__(self, other):
        from .constraints.relational import LessEqual

        return LessEqual(self, other)

    def __ge__(self, other):
        from .constraints.relational import GreaterEqual

        return GreaterEqual(self, other)

    def __eq__(self, other):
        from .constraints.relational import Equal

        return Equal(self, other)

    def evaluate(self, values):
        """Evaluate the polynomial for a mapping keyed by variable or name."""

        if not isinstance(values, Mapping):
            raise InvalidExpressionError(
                "Expression values must be a mapping keyed by variable objects or names"
            )
        products = []
        for term in self.to_terms():
            factors = []
            for variable in term.variables:
                if variable in values:
                    value = values[variable]
                elif variable.name in values:
                    value = values[variable.name]
                else:
                    raise KeyError(f"Missing value for variable '{variable.name}'")
                if not is_finite_real(value, allow_bool=True):
                    raise InvalidExpressionError(
                        f"Value for variable '{variable.name}' must be a finite real number"
                    )
                factors.append(float(value))
            products.extend((coefficient, *factors) for coefficient in term._coefficient_contributions)
        try:
            result = finite_sum_products(products, self._constant_contributions)
        except OverflowError as exc:
            raise InvalidExpressionError("Expression evaluation overflowed") from exc
        return float(result)

    def __repr__(self):
        count = len(self._terms) if self._terms is not None else len(self._coeffs)
        return f"<Expression: {count} terms, constant={self.constant}>"

    def __str__(self):
        return self.to_readable_string()

    def to_readable_string(self):
        """Return a deterministic algebraic representation."""

        parts = [
            formatted
            for term in self.to_terms()
            if (formatted := self._format_term(term.coefficient, term.variables)) is not None
        ]
        if self.constant != 0.0 or not parts:
            parts.append(self._format_number(self.constant))

        expression = parts[0]
        for part in parts[1:]:
            expression += f" - {part[1:]}" if part.startswith("-") else f" + {part}"
        return expression

    @staticmethod
    def _format_number(value):
        number = float(value)
        return str(int(number)) if number.is_integer() else f"{number:.12g}"

    @classmethod
    def _format_term(cls, coefficient, variables):
        coefficient = float(coefficient)
        if coefficient == 0.0:
            return None
        if not variables:
            return cls._format_number(coefficient)
        body = "*".join(variable.name for variable in variables)
        magnitude = abs(coefficient)
        if magnitude != 1.0:
            body = f"{cls._format_number(magnitude)}*{body}"
        return f"-{body}" if coefficient < 0 else body

    @property
    def terms(self):
        """Return normalized symbolic terms."""

        return self.to_terms()

    @terms.setter
    def terms(self, value):
        """Replace and normalize the symbolic terms."""

        if not isinstance(value, list):
            raise ValueError("terms must be a list of Term objects")
        replacement = copy(self)
        replacement._terms = list(value)
        replacement._normalize_symbolic_terms()
        replacement._refresh_vectorized_storage()
        self.__dict__.update(replacement.__dict__)

    @property
    def constant(self):
        """Return the expression constant."""

        return self._constant

    @constant.setter
    def constant(self, value):
        """Set a finite real expression constant."""

        normalized = _finite_float(value, "Constant")
        self._constant = normalized
        self._constant_contributions = (normalized,)


def quicksum(items):
    """Build a sum in one allocation instead of repeated array concatenation."""

    try:
        items = iter(items)
    except TypeError as exc:
        raise InvalidExpressionError("quicksum expects an iterable") from exc
    expressions = []
    constant_contributions = []
    for item in items:
        if _is_real(item):
            constant_contributions.append(_finite_float(item, "quicksum item"))
        elif isinstance(item, Variable):
            expressions.append(item._to_expression())
        elif isinstance(item, Expression):
            expressions.append(item)
        else:
            raise InvalidExpressionError(
                f"quicksum expected variables, expressions, or real numbers; got {type(item).__name__}"
            )

    constant_contributions.extend(
        contribution
        for expression in expressions
        for contribution in expression._constant_contributions
    )
    if not expressions:
        expression = Expression()
        expression._set_constant_contributions(constant_contributions)
        return expression
    if all(expression._can_vectorize() for expression in expressions):
        return Expression._vectorized_sum(expressions, constant_contributions)
    result = Expression(
        terms=[term for expression in expressions for term in expression.to_terms()],
    )
    result._set_constant_contributions(constant_contributions)
    return result


def dot(coefficients, variables):
    """Return the dot product of coefficients and decision variables."""

    try:
        coefficients = list(coefficients)
        variables = list(variables)
    except TypeError as exc:
        raise InvalidExpressionError("dot arguments must be iterables") from exc
    if len(coefficients) != len(variables):
        raise InvalidExpressionError("dot arguments must have the same length")
    for index, coefficient in enumerate(coefficients):
        if not is_finite_real(coefficient):
            raise InvalidExpressionError(f"dot coefficient {index} must be a finite real number")
    for index, variable in enumerate(variables):
        if not isinstance(variable, Variable):
            raise InvalidExpressionError(f"dot variable {index} must be a decision variable")
    if not variables:
        return quicksum(())
    # Same result as quicksum(coefficient * variable, ...) without per-product expressions.
    terms = [Term(coefficient, (variable,)) for coefficient, variable in zip(coefficients, variables)]
    if any(variable.index is None for variable in variables):
        return Expression(terms=terms)
    return Expression._from_vectorized(
        np.fromiter((term.coefficient for term in terms), dtype=np.float64, count=len(terms)),
        np.column_stack(
            (
                np.fromiter((variable.index for variable in variables), np.int64, len(variables)),
                np.full(len(variables), -1, dtype=np.int64),
            )
        ),
        variables={variable.index: variable for variable in variables},
    )
