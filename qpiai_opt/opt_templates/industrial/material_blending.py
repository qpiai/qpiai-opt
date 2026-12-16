"""Material blending and product formulation: feeds, fuels, alloys, cement, food and chemicals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..._numeric import finite_sum_products
from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import Solution, Template, finite_real, positive_integer

_TOLERANCE = 1e-6
_INGREDIENT_FIELDS = ("cost", "available", "composition", "min_use", "fixed_cost")
_PRODUCT_FIELDS = ("quantity", "price", "specs", "shares", "max_ingredients", "min_inclusion")


@dataclass(frozen=True)
class BlendSolution(Solution):
    """``recipes`` maps each product to the amount of every ingredient in it, ``quantities``
    each product's amount and ``properties`` the blended value of every property.
    ``objective`` is ingredient and fixed costs minus product revenue."""

    recipes: dict
    quantities: dict
    properties: dict


class MaterialBlendingOptimization(Template):
    """Blend ingredients (raw materials, components, streams) into products that meet their
    specifications at least cost or most profit.

    ``ingredients`` maps each ingredient to its data: unit ``cost``, ``available`` amount
    (default unlimited), ``composition`` mapping properties to values (content, octane,
    sulphur, protein; blended as amount-weighted averages), ``min_use``, the least amount
    bought if any is used, and ``fixed_cost`` charged if it is used at all (a negative one, a
    credit for using it, needs a positive ``min_use`` to earn it). ``products`` maps
    each product to its data: ``quantity`` (an amount, or ``(least, most)``), unit ``price``
    (revenue, which with a quantity range makes the amounts decisions), ``specs`` mapping
    properties to ``(least, most)`` bounds of the blend (``None`` for no bound), ``shares``
    mapping ingredients to ``(least, most)`` fractions of the product, ``max_ingredients``
    and ``min_inclusion``, the least fraction of an ingredient that is used in it at all (one
    value for every ingredient, or a mapping from ingredient to fraction).

    Without ``min_use``, ``fixed_cost``, ``max_ingredients`` or ``min_inclusion`` the problem
    is a linear program.
    """

    formulations = ("LP", "MILP")

    def __init__(self, ingredients, products):
        if not hasattr(ingredients, "items") or not ingredients or not hasattr(products, "items") or not products:
            raise ValueError("ingredients and products must map names to their data")
        self.ingredients, self.products = list(ingredients), list(products)
        ingredient_count, P = len(self.ingredients), len(self.products)
        ing = [_fields(data, _INGREDIENT_FIELDS, f"Ingredient {name!r}") for name, data in ingredients.items()]
        prod = [_fields(data, _PRODUCT_FIELDS, f"Product {name!r}") for name, data in products.items()]
        self.properties = list(dict.fromkeys([*(k for d in ing for k in d.get("composition", {})),
                                              *(k for d in prod for k in d.get("specs", {}))]))
        K = len(self.properties)
        self.cost = np.array([finite_real(d.get("cost", 0.0), f"cost of {n!r}") for n, d in zip(self.ingredients, ing)])
        self.available = np.array([_amount(d.get("available", math.inf), f"available amount of {n!r}")
                                   for n, d in zip(self.ingredients, ing)])
        self.min_use = np.array([finite_real(d.get("min_use", 0.0), f"min_use of {n!r}", nonnegative=True)
                                 for n, d in zip(self.ingredients, ing)])
        self.fixed = np.array([finite_real(d.get("fixed_cost", 0.0), f"fixed_cost of {n!r}") for n, d in zip(self.ingredients, ing)])
        self.composition = np.zeros((ingredient_count, K))
        for i, (n, d) in enumerate(zip(self.ingredients, ing)):
            for k, value in d.get("composition", {}).items():
                self.composition[i, self.properties.index(k)] = finite_real(value, f"{k!r} of {n!r}")
        credited = [n for n, fixed, least in zip(self.ingredients, self.fixed, self.min_use) if fixed < 0 and least == 0]
        if credited:
            raise ValueError(f"Ingredient {credited[0]!r} has a negative fixed_cost but no min_use: any amount, however "
                             "small, would earn it; give the least amount that does")
        if (self.min_use > self.available).any():
            raise ValueError(f"Ingredient {self.ingredients[int(np.argmax(self.min_use > self.available))]!r} has min_use above "
                             "its available amount")

        self.low = np.zeros(P)
        self.high = np.zeros(P)
        self.price = np.zeros(P)
        self.spec = np.full((P, K, 2), [-math.inf, math.inf])
        self.share = np.tile([0.0, 1.0], (P, ingredient_count, 1))
        self.max_ingredients = [None] * P
        self.min_inclusion = np.zeros((P, ingredient_count))
        index = {n: i for i, n in enumerate(self.ingredients)}
        for p, (n, d) in enumerate(zip(self.products, prod)):
            if "quantity" not in d:
                raise ValueError(f"Product {n!r} needs a quantity")
            q = d["quantity"]
            low, high = (q, q) if not isinstance(q, (tuple, list)) else tuple(q)
            self.low[p] = finite_real(low, f"quantity of {n!r}", nonnegative=True)
            self.high[p] = _amount(high, f"quantity of {n!r}")
            if self.low[p] > self.high[p]:
                raise ValueError(f"Product {n!r} has a quantity range ending before it starts")
            self.price[p] = finite_real(d.get("price", 0.0), f"price of {n!r}")
            for k, bounds in d.get("specs", {}).items():
                self.spec[p, self.properties.index(k)] = _bounds(bounds, f"spec {k!r} of {n!r}")
            for name, bounds in d.get("shares", {}).items():
                if name not in index:
                    raise ValueError(f"Product {n!r} limits unknown ingredient {name!r}")
                self.share[p, index[name]] = _bounds(bounds, f"share of {name!r} in {n!r}", default=(0.0, 1.0))
            inclusion = d.get("min_inclusion", {})
            for name, fraction in (inclusion.items() if hasattr(inclusion, "items") else
                                   ((name, inclusion) for name in self.ingredients)):
                if name not in index:
                    raise ValueError(f"Product {n!r} names unknown ingredient {name!r}")
                self.min_inclusion[p, index[name]] = finite_real(fraction, f"min_inclusion of {name!r}", nonnegative=True)
            if d.get("max_ingredients") is not None:
                self.max_ingredients[p] = positive_integer(d["max_ingredients"], f"max_ingredients of {n!r}", minimum=0)
        if (self.share[:, :, 0] > self.share[:, :, 1]).any() or (self.share < 0).any() or (self.share[:, :, 0] > 1).any():
            raise ValueError("Ingredient shares must be fractions (least, most) with least <= most")
        if (self.min_inclusion > 1).any():
            raise ValueError("min_inclusion is a fraction of the product, at most 1")
        self.integer = bool((self.min_use > 0).any() or (self.fixed != 0).any() or any(m is not None for m in self.max_ingredients)
                            or (self.min_inclusion > 0).any())

    def _formulation(self, formulation):
        # Integer decisions make the mixed-integer model the default.
        return super()._formulation("MILP" if formulation is None and self.integer else formulation)

    def _cap(self, p):
        """Return the most of product ``p`` that can be made (``inf`` when unbounded)."""

        # A product is made of its ingredients, so their supply bounds it too.
        return float(min(self.high[p], self.available.sum()))

    def _build(self, formulation, penalty):
        if formulation == "LP" and self.integer:
            raise ValueError("min_use, fixed_cost, max_ingredients and min_inclusion need formulation='MILP'")
        ingredient_count, P = len(self.ingredients), len(self.products)
        model = Model("material_blending")
        q = [[Continuous(f"q[{i},{p}]", 0.0) for p in range(P)] for i in range(ingredient_count)]
        amount = []
        for p in range(P):
            total = quicksum(q[i][p] for i in range(ingredient_count))
            if self.low[p] == self.high[p]:
                Q = float(self.low[p])
                model.add_constraint(total == Q, label=f"quantity[{p}]")
            else:
                # The bound stays at the least quantity when supply falls short (infeasible).
                Q = Continuous(f"Q[{p}]", float(self.low[p]), max(self._cap(p), float(self.low[p])))
                model.add_constraint(total == Q, label=f"quantity[{p}]")
            amount.append(Q)
            for k in range(len(self.properties)):
                low, high = self.spec[p, k]
                blend = quicksum(float(self.composition[i, k]) * q[i][p] for i in range(ingredient_count) if self.composition[i, k])
                if np.isfinite(low):
                    model.add_constraint(blend >= float(low) * Q, label=f"spec_min[{p},{k}]")
                if np.isfinite(high):
                    model.add_constraint(blend <= float(high) * Q, label=f"spec_max[{p},{k}]")
            for i in range(ingredient_count):
                least, most = self.share[p, i]
                if least > 0:
                    model.add_constraint(q[i][p] >= float(least) * Q)
                if most < 1:
                    model.add_constraint(q[i][p] <= float(most) * Q)
        cost = [float(self.cost[i]) * q[i][p] for i in range(ingredient_count) for p in range(P) if self.cost[i]]
        cost += [-float(self.price[p]) * amount[p] for p in range(P) if self.price[p]]
        for i in range(ingredient_count):
            used = quicksum(q[i][p] for p in range(P))
            if np.isfinite(self.available[i]):
                model.add_constraint(used <= float(self.available[i]), label=f"available[{i}]")
            if self.min_use[i] > 0 or self.fixed[i]:
                # u[i] = 1 when the ingredient is bought at all.
                u = Binary(f"u[{i}]")
                cap = min(float(self.available[i]), math.fsum(self._cap(p) for p in range(P)))
                if not math.isfinite(cap):
                    raise ValueError(f"Ingredient {self.ingredients[i]!r} has min_use or fixed_cost but no finite bound on "
                                     "its use; give its available amount or the products' most quantity")
                model.add_constraint(used <= cap * u, label=f"bought[{i}]")
                if self.min_use[i] > 0:
                    model.add_constraint(used >= float(self.min_use[i]) * u, label=f"min_use[{i}]")
                if self.fixed[i]:
                    cost.append(float(self.fixed[i]) * u)
        for p in range(P):
            limited = self.max_ingredients[p] is not None
            chosen = []
            for i in range(ingredient_count):
                if not limited and not self.min_inclusion[p, i]:
                    continue
                cap = self._cap(p)
                if not math.isfinite(cap):
                    raise ValueError(f"Product {self.products[p]!r} needs a finite most quantity for max_ingredients "
                                     "or min_inclusion")
                z = Binary(f"z[{i},{p}]")
                chosen.append(z)
                model.add_constraint(q[i][p] <= cap * z)
                if self.min_inclusion[p, i]:
                    # Used at all, then at least the fraction: q >= m Q - m cap (1 - z).
                    m = float(self.min_inclusion[p, i])
                    model.add_constraint(q[i][p] >= m * amount[p] - m * cap * (1 - z), label=f"inclusion[{i},{p}]")
            if limited:
                model.add_constraint(quicksum(chosen) <= self.max_ingredients[p], label=f"max_ingredients[{p}]")
        model.minimize(quicksum(cost))
        return model

    def _decode(self, values, result):
        ingredient_count, P = len(self.ingredients), len(self.products)
        amounts = np.array([[max(float(values[f"q[{i},{p}]"]), 0.0) for p in range(P)] for i in range(ingredient_count)]).reshape(ingredient_count, P)
        # An indicator the solver left at 0 bounds the amounts by 0: what remains is round-off.
        for i in range(ingredient_count):
            if values.get(f"u[{i}]", 1) <= 0.5:
                amounts[i] = 0.0
            for p in range(P):
                if values.get(f"z[{i},{p}]", 1) <= 0.5:
                    amounts[i, p] = 0.0
        return self.evaluate({self.products[p]: {self.ingredients[i]: float(amounts[i, p]) for i in range(ingredient_count) if amounts[i, p] > 0}
                              for p in range(P)}, result)

    def evaluate(self, recipes, result=None):
        """Return the solution for ``recipes`` (product to ``{ingredient: amount}``), with its
        cost and every violated requirement."""

        ingredient_count, P = len(self.ingredients), len(self.products)
        index = {n: i for i, n in enumerate(self.ingredients)}
        product = {n: p for p, n in enumerate(self.products)}
        amounts = np.zeros((ingredient_count, P))
        for name, recipe in recipes.items():
            if name not in product:
                raise ValueError(f"recipes name unknown product {name!r}")
            for ingredient, value in recipe.items():
                if ingredient not in index:
                    raise ValueError(f"The recipe of {name!r} names unknown ingredient {ingredient!r}")
                amounts[index[ingredient], product[name]] = finite_real(value, f"amount of {ingredient!r} in {name!r}")
        quantity = np.array([math.fsum(amounts[:, p]) for p in range(amounts.shape[1])])
        used = np.array([math.fsum(row) for row in amounts])
        scale = _TOLERANCE * np.maximum(1.0, np.maximum(np.abs(quantity), self.low))
        # Any positive amount is used, and bought: however small, it takes a fixed cost and
        # counts towards the ingredient limits.
        present = amounts > 0
        violations, properties = [], {}
        bought = present.any(axis=1)
        for p, name in enumerate(self.products):
            Q = quantity[p]
            violations += [f"{self.ingredients[i]!r} has the negative amount {amounts[i, p]:g} in {name!r}"
                           for i in np.flatnonzero(amounts[:, p] < 0)]
            if (self.low[p] > 0 and Q <= 0) or not self.low[p] - scale[p] <= Q <= self.high[p] + scale[p]:
                violations.append(f"Product {name!r} amounts to {Q:g}, outside its quantity")
            share = amounts[:, p] / Q if Q > 0 else np.zeros(ingredient_count)
            values = []
            for property_values in self.composition.T:
                if Q <= 0:
                    values.append(math.nan)
                    continue
                products = list(zip(property_values.tolist(), amounts[:, p].tolist()))
                try:
                    numerator = finite_sum_products(products)
                except OverflowError:
                    numerator = None
                if numerator is not None and (Q >= 1.0 or abs(numerator) >= np.finfo(float).tiny):
                    values.append(numerator / Q)
                    continue
                exact_quantity = sum((Fraction(amount) for _, amount in products), Fraction())
                exact_numerator = sum((Fraction(value) * Fraction(amount) for value, amount in products), Fraction())
                values.append(float(exact_numerator / exact_quantity))
            properties[name] = dict(zip(self.properties, values))
            for k, prop in enumerate(self.properties):
                low, high = self.spec[p, k]
                tight = _TOLERANCE * max(1.0, abs(low) if np.isfinite(low) else 1.0, abs(high) if np.isfinite(high) else 1.0)
                if Q > 0 and (values[k] < low - tight or values[k] > high + tight):
                    violations.append(f"Product {name!r} has {prop!r} {values[k]:g}, outside its spec")
            for i in range(ingredient_count):
                least, most = self.share[p, i]
                if Q > 0 and (share[i] < least - _TOLERANCE or share[i] > most + _TOLERANCE):
                    violations.append(f"{self.ingredients[i]!r} makes {share[i]:.6g} of {name!r}, outside its share")
                if present[i, p] and share[i] < self.min_inclusion[p, i] - _TOLERANCE:
                    violations.append(f"{self.ingredients[i]!r} is used in {name!r} below its minimum inclusion")
            count = int(present[:, p].sum())
            if self.max_ingredients[p] is not None and count > self.max_ingredients[p]:
                violations.append(f"Product {name!r} uses {count} ingredients, more than {self.max_ingredients[p]}")
        for i, name in enumerate(self.ingredients):
            if used[i] > self.available[i] + _TOLERANCE * max(1.0, self.available[i]):
                violations.append(f"{name!r} is used {used[i]:g}, beyond the {self.available[i]:g} available")
            if bought[i] and used[i] < self.min_use[i] - _TOLERANCE * max(1.0, self.min_use[i]):
                violations.append(f"{name!r} is used {used[i]:g}, below its minimum purchase {self.min_use[i]:g}")
        cost = finite_sum_products(
            (pair for i in range(ingredient_count) for p in range(P)
             for pair in ((self.cost[i], amounts[i, p]), (-self.price[p], amounts[i, p]))),
            self.fixed[bought],
        )
        return BlendSolution(cost, tuple(violations), result,
                             {self.products[p]: {self.ingredients[i]: float(amounts[i, p]) for i in range(ingredient_count) if present[i, p]}
                              for p in range(P)},
                             dict(zip(self.products, quantity.tolist())), properties)


def _fields(data, fields, name):
    data = data or {}
    unknown = [key for key in data if key not in fields]
    if unknown:
        raise ValueError(f"{name} has unknown field {unknown[0]!r}; fields are {', '.join(fields)}")
    return data


def _amount(value, name):
    return math.inf if value == math.inf or value is None else finite_real(value, name, nonnegative=True)


def _bounds(bounds, name, default=(-math.inf, math.inf)):
    if len(bounds) != 2:
        raise ValueError(f"{name} must be (least, most)")
    low = default[0] if bounds[0] is None else finite_real(bounds[0], name)
    high = default[1] if bounds[1] is None else finite_real(bounds[1], name)
    if low > high:
        raise ValueError(f"{name} has least above most")
    return low, high
