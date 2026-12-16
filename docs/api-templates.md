# Combinatorial template API reference

Classes for standard combinatorial and network optimization problems, imported from `qpiai_opt.opt_templates`. This page also defines the interface and input rules shared by every template. Application-specific classes are in the [industrial template reference](api-templates-industrial.md), and the [template guide](templates.md) explains how to choose and solve a template.

```python
import os

from qpiai_opt.opt_solvers import Client

client = Client(api_key=os.environ["QPIAI_OPT_API_KEY"])
```

The examples below use this client and solve locally, which consumes no platform credits.

## Common interface

Every template is constructed from problem data and provides the members below. Construction validates the data and performs no solve.

### Attribute: `formulations`

```python
formulations: tuple[str, ...]
```

Formulation names the template supports, default first. Names come from `"LP"`, `"MILP"`, `"QUBO"`, `"HUBO"`, and `"ISING"`. Each class section lists its own.

### Method: `to_model`

```text
to_model(formulation: 'str | None' = None, *, penalty: 'float | None' = None) -> 'Model'
```

Return a new [`Model`](api-modeller.md#class-model) of the instance.

| Parameter | Type | Contract |
| --- | --- | --- |
| `formulation` | `str` or `None` | A name in `formulations`, case ignored. `None` selects the default. Any other value raises `ValueError` with the supported names. |
| `penalty` | `float` or `None` | Weight of the constraint penalties, finite and positive. `None` computes a weight that keeps every optimum feasible. Supplying a value for a formulation without constraint penalties raises `ValueError`. |

Formulations that a class does not build directly are exact transformations of one that it does: Ising by $x=(1+s)/2$, QUBO from HUBO by Rosenberg quadratization, HUBO from QUBO as a polynomial of degree two, and MILP from QUBO or HUBO by product linearization. Auxiliary variables introduced by these transformations have names beginning with `__qpiai_product`.

### Method: `solve`

```text
solve(
    *,
    formulation: 'str | None' = None,
    mode: 'str' = 'local',
    client=None,
    allow_platform: 'bool' = False,
    penalty: 'float | None' = None,
    **options,
) -> 'Solution'
```

Build the model, solve it, and return the decoded solution.

| Parameter | Type | Contract |
| --- | --- | --- |
| `formulation` | `str` or `None` | As in `to_model()`. |
| `mode` | `str` | `"local"`, `"platform"`, or `"auto"`, case ignored. `"auto"` solves locally and uses the platform only after `LocalLimitExceeded`, and only with `allow_platform=True`. Other values raise `ValueError`. |
| `client` | [`Client`](api-solvers.md#class-client) | Required for classical solving in every mode. Gate-based algorithms follow the [client rules of that route](quantum-optimization.md). |
| `allow_platform` | `bool` | Permits the platform fallback of `"auto"`. Other types raise `TypeError`. |
| `penalty` | `float` or `None` | As in `to_model()`. |
| `options` | keywords | Passed to the solver: the [options](local-solving.md#local-options) of the chosen formulation, `hardware` and `tier` with `mode="platform"`, or `algorithm` and `execution` for [gate-based optimization](quantum-optimization.md). Unsupported names raise `ValueError`. |

With `mode="platform"`, omitted settings take these values:

| Formulation | Platform setting |
| --- | --- |
| `LP`, `MILP` | `MILPSolverConfig(time_limit=300.0, mip_rel_gap=1e-4)`, used when none of `config`, `time_limit`, `mip_rel_gap`, and `node_limit` is supplied |
| `QUBO`, `ISING` | `max_evaluations=10000`. The Ising model is solved as its equivalent QUBO. |
| `HUBO` | 1,000 reads of 100 sweeps |

`algorithm=` solves the QUBO or Ising formulation. Without `formulation`, the first of the two in `formulations` is used. Any other formulation raises `ValueError`, as does a template that has neither.

Solver, authentication, and transport errors propagate as they do from [`solve()`](api-solvers.md#function-solve). Decoding raises the errors listed under `interpret()`.

### Method: `interpret`

```text
interpret(result) -> 'Solution'
```

Decode a solver result obtained from a model of the same instance, in any of its formulations. Use it when a model from `to_model()` was solved separately.

| Condition | Outcome |
| --- | --- |
| The result has an assignment | Returns the solution, with every unmet requirement listed in `violations` |
| An LP or MILP result has no assignment | Raises `RuntimeError`, stating whether the instance is infeasible, unbounded, or stopped at a limit |
| A gate-based run has no feasible sample | Raises `RuntimeError`. With `sample_selection="most_likely"`, the most likely sample is decoded and its violations are listed instead. |
| A proven LP or MILP optimum violates the problem data after decoding | Raises [`NumericalStabilityError`](exceptions.md#modeller-exceptions) |

## Class: `Solution`

```text
Solution(objective: 'float', violations: 'tuple[str, ...]', result: 'Any') -> None
```

Frozen dataclass returned by every template. Each template returns a subclass that adds the fields listed in its section.

| Member | Type | Meaning |
| --- | --- | --- |
| `objective` | `float` | Objective of the problem as defined in the class section, without constraint penalties. |
| `violations` | `tuple[str, ...]` | One message for each requirement the solution does not meet. Empty for a feasible solution. |
| `result` | solver result | The [`SolveResult`](api-solvers.md#type-alias-solveresult) or [`QuantumResult`](api-quantum.md#class-quantumresult) that was decoded. `result.info()` reports termination, optimality, and guarantee. |
| `feasible` | `bool` property | `True` when `violations` is empty. |

## Input conventions

These rules apply to every template unless a parameter states otherwise.

Array parameters accept nested sequences or NumPy arrays of finite real numbers. Complex numbers, dates, text, and integers that a 64-bit float cannot represent exactly raise `ValueError`. Parameters of type `bool` accept only Python and NumPy Booleans and raise `TypeError` otherwise.

Indices are zero-based. Labels, where accepted, are hashable Python values and are returned unchanged in the solution.

### Graph inputs

A graph is a NetworkX graph or a list of edges. NetworkX is not a dependency of the SDK.

| Edge | Meaning |
| --- | --- |
| `(u, v)` | Edge with default attributes |
| `(u, v, weight)` | Edge with a numeric weight |
| `(u, v, {"weight": value})` | Edge with named attributes |

Edge weights default to 1 and may be any finite real number unless a class states otherwise. Self-loops raise `ValueError`. An edge list defines only the nodes its edges join, so isolated nodes require a NetworkX graph or a parameter that names them.

`Matching`, [`InterconnectTopologyOptimization`](api-templates-industrial.md#class-interconnecttopologyoptimization), and the [network classes](#network-flow-and-design) keep repeated edges as parallel edges. Other classes add the weights of repeated edges. When the input has parallel edges, the classes that keep them report every edge as `(u, v, k)`, where `k` numbers the edges between two nodes from 0. For a NetworkX multigraph, `Matching`, `MinimumSpanningTree`, and `SteinerTree` always report edges this way, with the key of the graph as `k`.

## Assignment

### Class: `LinearAssignment`

```text
LinearAssignment(costs, *, size=None, maximize=False)
```

Assign rows to columns at minimum total cost, using each row and each column at most once.

```latex
$$
\min_{x}\sum_{i,j}c_{ij}x_{ij},\qquad \sum_j x_{ij}\le 1,\quad \sum_i x_{ij}\le 1,\quad \sum_{i,j}x_{ij}=k,\quad x_{ij}\in\{0,1\}
$$
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `costs` | rows × columns array | Cost $c_{ij}$. `inf` or `nan` forbids the pair, and `-inf` is rejected. The matrix may be rectangular. |
| `size` | `int` or `None` | Number of pairs $k$, from 0 to the smaller dimension. `None` uses the smaller dimension. |
| `maximize` | `bool` | `True` maximizes the total instead. |

Formulations: `LP` (default), `MILP`, `QUBO`, `ISING`, `HUBO`.

Returns `AssignmentSolution`, whose `assignment: dict[int, int]` maps each assigned row to its column.

```python
from qpiai_opt.opt_templates import LinearAssignment

costs = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
problem = LinearAssignment(costs)
solution = problem.solve(client=client)

print(solution.assignment)  # {0: 1, 1: 0, 2: 2}
print(solution.objective)  # 5.0
```

### Class: `GeneralizedAssignment`

```text
GeneralizedAssignment(costs, requirements, capacities)
```

Assign every task to exactly one agent at minimum cost, within the capacity of each agent.

```latex
$$
\min_x\sum_{a,t}c_{at}x_{at},\qquad \sum_a x_{at}=1\ \ \forall t,\quad \sum_t r_{atd}\,x_{at}\le b_{ad}\ \ \forall a,d,\quad x_{at}\in\{0,1\}
$$
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `costs` | agents × tasks array | Cost $c_{at}$. `inf` or `nan` forbids the pair, and `-inf` is rejected. Every task needs at least one allowed agent. |
| `requirements` | agents × tasks array, or agents × tasks × resources array | Non-negative amount $r_{atd}$ that the task uses on the agent. |
| `capacities` | one value per agent, or agents × resources array | Non-negative capacity $b_{ad}$, with the same resources as `requirements`. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `AssignmentSolution`, whose `assignment: dict[int, int]` maps each task to its agent.

```python
from qpiai_opt.opt_templates import GeneralizedAssignment

problem = GeneralizedAssignment(
    costs=[[6, 9, 4], [8, 5, 7]],
    requirements=[[3, 4, 3], [4, 3, 4]],
    capacities=[6, 5],
)
solution = problem.solve(client=client)

print(solution.assignment)  # {0: 0, 1: 1, 2: 0}
print(solution.objective)  # 15.0
```

### Class: `QuadraticAssignment`

```text
QuadraticAssignment(flows, distances, *, costs=None)
```

Place facilities at distinct locations at minimum total flow multiplied by distance.

```latex
$$
\min_{\pi}\ \sum_{i,j} f_{ij}\,d_{\pi(i)\pi(j)}+\sum_i c_{i\pi(i)}
$$
```

The first sum covers ordered pairs, so a symmetric flow matrix counts each pair twice.

| Parameter | Type | Contract |
| --- | --- | --- |
| `flows` | facilities × facilities array | Flow $f_{ij}$ from facility $i$ to facility $j$. |
| `distances` | locations × locations array | Distance $d_{kl}$ from location $k$ to location $l$. There must be at least as many locations as facilities. |
| `costs` | facilities × locations array or `None` | Placement cost $c_{ik}$. `inf` or `nan` forbids the placement, and `-inf` is rejected. Every facility needs an allowed location. `None` is zero. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`. The MILP formulation requires non-negative `flows` and `distances`.

Returns `AssignmentSolution`, whose `assignment: dict[int, int]` maps each facility to its location.

```python
from qpiai_opt.opt_templates import QuadraticAssignment

problem = QuadraticAssignment(
    flows=[[0, 5, 2], [0, 0, 3], [0, 0, 0]],
    distances=[[0, 8, 15], [8, 0, 13], [15, 13, 0]],
)
solution = problem.solve(client=client)

print(solution.assignment)  # {0: 0, 1: 1, 2: 2}
print(solution.objective)  # 109.0
```

## Graph partitioning and colouring

### Class: `MaxCut`

```text
MaxCut(graph, *, fixed=None, size=None)
```

Divide the nodes of a weighted graph into two sides so that the edges between them have maximum total weight.

```latex
$$
\max_{x\in\{0,1\}^n}\ \sum_{(u,v)\in E}w_{uv}\,(x_u+x_v-2x_ux_v)
$$
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `graph` | [graph](#graph-inputs) | Edge weights $w_{uv}$ may be negative. |
| `fixed` | mapping or `None` | Node of the graph to its required side, 0 or 1. |
| `size` | `int` or `None` | Exact number of nodes on side 1. It must be attainable given `fixed`. |

Formulations: `QUBO` (default), `ISING`, `MILP`, `HUBO`.

Returns `CutSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `partition` | `tuple[list, list]` | Nodes on side 0 and nodes on side 1. |
| `cut_edges` | `list[tuple]` | Node pairs joined by an edge between the two sides, each listed once. |

```python
from qpiai_opt.opt_templates import MaxCut

problem = MaxCut([(0, 1, 3), (1, 2, 2), (2, 3, 4), (3, 0, 1), (0, 2, 5)], fixed={0: 0})
solution = problem.solve(client=client)

print(solution.partition)  # ([0, 3], [1, 2])
print(solution.cut_edges)  # [(0, 1), (2, 3), (0, 2)]
print(solution.objective)  # 12.0
```

### Class: `GraphPartitioning`

```text
GraphPartitioning(graph, parts=2, *, node_weights=None, imbalance=0.0)
```

Divide the nodes of a graph into balanced parts so that the edges between different parts have minimum total weight.

| Parameter | Type | Contract |
| --- | --- | --- |
| `graph` | [graph](#graph-inputs) | Edge weights must be non-negative. |
| `parts` | `int` | Number of parts $k$, at least 2. |
| `node_weights` | mapping or `None` | Node to a non-negative weight, or to a vector of weights. Every node of the graph needs an entry, and other nodes named here are added as isolated nodes. `None` gives each node weight 1. |
| `imbalance` | `float` | Non-negative tolerance $\epsilon$ in the limits below. |

Let $W$ be the total of one weight dimension. Each part holds at most $(1+\epsilon)\lceil W/k\rceil$ of that dimension if all its weights are integers, and at most $(1+\epsilon)W/k$ otherwise.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`. The QUBO, HUBO, and ISING formulations require integer node weights.

Returns `PartitionSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `parts` | `list[list]` | Nodes of each part. |
| `assignment` | `dict` | Part index of each node. |

```python
from qpiai_opt.opt_templates import GraphPartitioning

edges = [(0, 1, 5), (1, 2, 5), (0, 2, 5), (2, 3, 1), (3, 4, 5), (4, 5, 5), (3, 5, 5)]
problem = GraphPartitioning(edges, parts=2)
solution = problem.solve(client=client)

print(sorted(solution.parts))  # [[0, 1, 2], [3, 4, 5]]
print(solution.objective)  # 1.0
```

### Class: `NumberPartitioning`

```text
NumberPartitioning(numbers, parts=2, *, balanced=False)
```

Divide numbers into groups whose sums are as equal as possible.

```latex
$$
\min\ \sum_{p=1}^{k}\left(S_p-\frac{1}{k}\sum_{i}a_i\right)^2,\qquad S_p=\sum_{i\in p}a_i
$$
```

For two groups the objective equals half the squared difference of the sums.

| Parameter | Type | Contract |
| --- | --- | --- |
| `numbers` | one-dimensional array | Values $a_i$, of either sign. |
| `parts` | `int` | Number of groups $k$, at least 2. |
| `balanced` | `bool` | `True` requires group sizes to differ by at most one. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `NumberPartitionSolution`. Its members are positions in `numbers`.

| Field | Type | Meaning |
| --- | --- | --- |
| `parts` | `list[list[int]]` | Positions in each group. |
| `assignment` | `dict[int, int]` | Group of each position. |
| `part_sums` | `list[float]` | Sum of each group. |
| `difference` | `float` | Largest group sum minus the smallest. |

```python
from qpiai_opt.opt_templates import NumberPartitioning

problem = NumberPartitioning([8, 7, 6, 5, 4])
solution = problem.solve(client=client)

print(sorted(solution.part_sums))  # [15.0, 15.0]
print(solution.difference)  # 0.0
print(solution.objective)  # 0.0
```

### Class: `GraphColoring`

```text
GraphColoring(graph, colors=None, *, allowed=None, fixed=None)
```

Colour the nodes of a graph so that adjacent nodes have different colours.

| Parameter | Type | Contract |
| --- | --- | --- |
| `graph` | [graph](#graph-inputs) | Edge weights have no effect. |
| `colors` | `int` or `None` | Number of available colours, numbered from 0. Any valid colouring with them is accepted. `None` minimizes the number of colours used. |
| `allowed` | mapping or `None` | Node to the colours it may take. |
| `fixed` | mapping or `None` | Node to its required colour. |

Colours are non-negative integers, smaller than `colors` when that is given. A node left without an admissible colour raises `ValueError`. Nodes named only in `allowed` or `fixed` are added as isolated nodes.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `ColoringSolution`, whose `objective` is the number of colours used:

| Field | Type | Meaning |
| --- | --- | --- |
| `coloring` | `dict` | Colour of each node. |
| `colors_used` | `int` | Number of distinct colours. |

```python
from qpiai_opt.opt_templates import GraphColoring

problem = GraphColoring([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")], fixed={"a": 0, "b": 1, "d": 0})
solution = problem.solve(client=client)

print(solution.coloring)  # {'a': 0, 'b': 1, 'c': 2, 'd': 0}
print(solution.colors_used)  # 3
```

## Knapsack and bin packing

### Class: `Knapsack`

```text
Knapsack(values, weights, capacity, *, max_copies=None, pair_values=None)
```

Select items of maximum total value within capacity.

```latex
$$
\max_q\ \sum_i v_iq_i+\sum_{i<j}(p_{ij}+p_{ji})\,q_iq_j,\qquad \sum_i w_{id}\,q_i\le c_d\ \ \forall d,\quad q_i\in\{0,\dots,u_i\}
$$
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `values` | one value per item | Value $v_i$ of one copy. |
| `weights` | one value per item, or items × dimensions array | Non-negative weight $w_{id}$ of one copy. |
| `capacity` | number, or one value per dimension | Non-negative capacity $c_d$. |
| `max_copies` | one integer per item or `None` | Copies $u_i$ available, at least 0. `None` allows one copy of each item. |
| `pair_values` | items × items array or `None` | Value earned when both items of a pair are packed. $p_{ij}$ and $p_{ji}$ are added and the diagonal is ignored, so state each pair value once. Requires every `max_copies` entry to be at most 1. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `KnapsackSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `quantities` | `list[int]` | Copies packed of each item. |
| `loads` | `list[float]` | Capacity used in each dimension. |

```python
from qpiai_opt.opt_templates import Knapsack

problem = Knapsack(values=[60, 100, 120], weights=[10, 20, 30], capacity=50)
solution = problem.solve(client=client)

print(solution.quantities)  # [0, 1, 1]
print(solution.loads)  # [50.0]
print(solution.objective)  # 220.0
```

### Class: `MultipleKnapsack`

```text
MultipleKnapsack(values, weights, capacities)
```

Pack each item into at most one of several knapsacks so that the packed items have maximum total value.

| Parameter | Type | Contract |
| --- | --- | --- |
| `values` | one value per item | Value of the item. |
| `weights` | one value per item, or items × dimensions array | Non-negative weight of the item. |
| `capacities` | one value per knapsack, or knapsacks × dimensions array | Non-negative capacity, with the same dimensions as `weights`. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `MultipleKnapsackSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `assignment` | `dict[int, int]` | Knapsack of each packed item. |
| `loads` | `list[list[float]]` | Capacity used in each knapsack, by dimension. |

```python
from qpiai_opt.opt_templates import MultipleKnapsack

problem = MultipleKnapsack(values=[10, 7, 6], weights=[5, 4, 3], capacities=[5, 4])
solution = problem.solve(client=client)

print(solution.assignment)  # {0: 0, 1: 1}
print(solution.loads)  # [[5.0], [4.0]]
print(solution.objective)  # 17.0
```

### Class: `BinPacking`

```text
BinPacking(sizes, capacity=None, *, bins=None, costs=None)
```

Pack every item into bins at minimum total bin cost.

| Parameter | Type | Contract |
| --- | --- | --- |
| `sizes` | one value per item, or items × dimensions array | Non-negative item size. |
| `capacity` | number, or one value per dimension | Capacity of identical bins, available without limit. The number of bins used is minimized. |
| `bins` | one value per bin, or bins × dimensions array | Capacity of each available bin, for bins that differ. |
| `costs` | one value per bin or `None` | Cost of using each bin listed in `bins`. `None` gives each bin cost 1. |

Give either `capacity` or `bins`. `costs` is accepted only with `bins`. An item that fits in no bin raises `ValueError`.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `BinPackingSolution`, whose `bins: dict[int, list[int]]` maps each used bin to the items it holds.

```python
from qpiai_opt.opt_templates import BinPacking

problem = BinPacking(sizes=[6, 5, 4, 3], capacity=9)
solution = problem.solve(client=client)

print(sorted(solution.bins.values()))  # [[0, 3], [1, 2]]
print(solution.objective)  # 2.0
```

## Set selection

`SetCover`, `SetPacking`, `SetPartitioning`, and `MaximumCoverage` take `subsets` as a mapping from label to elements, or as a sequence of element collections labelled by position. Subset costs and weights are a mapping with an entry for every label, or a sequence in the order of `subsets`.

### Class: `SetCover`

```text
SetCover(subsets, costs=None, *, universe=None)
```

Choose subsets of minimum total cost that together contain every element.

| Parameter | Type | Contract |
| --- | --- | --- |
| `subsets` | mapping or sequence | Elements of each subset. |
| `costs` | mapping, sequence, or `None` | Cost of each subset. `None` gives each subset cost 1. |
| `universe` | iterable or `None` | Elements to cover, each in at least one subset. `None` requires all elements. |

Formulations: `MILP` (default), `HUBO`, `QUBO`, `ISING`. The HUBO formulation accepts at most 20 subsets per element.

Returns `SetSelectionSolution`, whose `selected: list` holds the labels of the chosen subsets.

```python
from qpiai_opt.opt_templates import SetCover

problem = SetCover(
    {"north": [1, 2, 3], "east": [2, 4], "south": [3, 4, 5], "west": [5]},
    costs={"north": 5, "east": 4, "south": 4, "west": 3},
)
solution = problem.solve(client=client)

print(solution.selected)  # ['north', 'south']
print(solution.objective)  # 9.0
```

### Class: `SetPacking`

```text
SetPacking(subsets, weights=None)
```

Choose pairwise disjoint subsets of maximum total weight.

| Parameter | Type | Contract |
| --- | --- | --- |
| `subsets` | mapping or sequence | Elements of each subset. |
| `weights` | mapping, sequence, or `None` | Weight of each subset. `None` gives each subset weight 1. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `SetSelectionSolution`, whose `selected: list` holds the labels of the chosen subsets.

```python
from qpiai_opt.opt_templates import SetPacking

problem = SetPacking({"p": [1, 2], "q": [2, 3], "r": [3, 4]}, weights={"p": 4, "q": 7, "r": 5})
solution = problem.solve(client=client)

print(solution.selected)  # ['p', 'r']
print(solution.objective)  # 9.0
```

### Class: `SetPartitioning`

```text
SetPartitioning(subsets, costs=None, *, universe=None)
```

Choose subsets of minimum total cost that contain every element exactly once.

| Parameter | Type | Contract |
| --- | --- | --- |
| `subsets` | mapping or sequence | Elements of each subset. |
| `costs` | mapping, sequence, or `None` | Cost of each subset. `None` gives each subset cost 1. |
| `universe` | iterable or `None` | Elements to contain exactly once, each in at least one subset. Other elements are unrestricted. `None` requires all elements. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `SetSelectionSolution`, whose `selected: list` holds the labels of the chosen subsets.

```python
from qpiai_opt.opt_templates import SetPartitioning

problem = SetPartitioning(
    {"p": [1, 2], "q": [3], "r": [2, 3], "s": [1]},
    costs={"p": 4, "q": 3, "r": 3, "s": 2},
)
solution = problem.solve(client=client)

print(solution.selected)  # ['r', 's']
print(solution.objective)  # 5.0
```

### Class: `MaximumCoverage`

```text
MaximumCoverage(subsets, budget, *, costs=None, element_weights=None)
```

Choose subsets within a budget so that the elements they contain have maximum total weight.

| Parameter | Type | Contract |
| --- | --- | --- |
| `subsets` | mapping or sequence | Elements of each subset. |
| `budget` | `float` | Non-negative limit on the number of subsets, or on their total cost when `costs` is given. |
| `costs` | mapping, sequence, or `None` | Non-negative cost of each subset. |
| `element_weights` | mapping or `None` | Element to non-negative weight. Elements not listed have weight 1. |

Formulations: `MILP` (default), `HUBO`, `QUBO`, `ISING`. The HUBO formulation accepts at most 20 subsets per element.

Returns `CoverageSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `selected` | `list` | Labels of the chosen subsets. |
| `covered` | `list` | Elements they contain. |

```python
from qpiai_opt.opt_templates import MaximumCoverage

problem = MaximumCoverage({"p": [1, 2, 3], "q": [3, 4], "r": [4, 5, 6]}, budget=2)
solution = problem.solve(client=client)

print(solution.selected)  # ['p', 'r']
print(solution.covered)  # [1, 2, 3, 4, 5, 6]
print(solution.objective)  # 6.0
```

## Vertex selection

`MaximumIndependentSet`, `MaximumClique`, and `MinimumVertexCover` take a [graph](#graph-inputs), whose edge weights have no effect, and `weights`, a mapping from node to weight. Nodes not listed have weight 1, and nodes named only in `weights` are added as isolated nodes. All three return `VertexSetSolution`, whose `vertices: list` holds the selected nodes and whose `objective` is their total weight.

### Class: `MaximumIndependentSet`

```text
MaximumIndependentSet(graph, weights=None)
```

Select nodes of maximum total weight, no two of them adjacent.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

```python
from qpiai_opt.opt_templates import MaximumIndependentSet

problem = MaximumIndependentSet([("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")])
solution = problem.solve(client=client)

print(solution.vertices)  # ['a', 'c', 'e']
print(solution.objective)  # 3.0
```

### Class: `MaximumClique`

```text
MaximumClique(graph, weights=None)
```

Select nodes of maximum total weight, every two of them adjacent.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

```python
from qpiai_opt.opt_templates import MaximumClique

problem = MaximumClique([("a", "b"), ("b", "c"), ("a", "c"), ("c", "d")])
solution = problem.solve(client=client)

print(solution.vertices)  # ['a', 'b', 'c']
print(solution.objective)  # 3.0
```

### Class: `MinimumVertexCover`

```text
MinimumVertexCover(graph, weights=None)
```

Select nodes of minimum total weight so that every edge has at least one selected endpoint.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

```python
from qpiai_opt.opt_templates import MinimumVertexCover

problem = MinimumVertexCover([("a", "b"), ("a", "c"), ("a", "d"), ("d", "e")], weights={"d": 1, "e": 3})
solution = problem.solve(client=client)

print(solution.vertices)  # ['a', 'd']
print(solution.objective)  # 2.0
```

## Matching and satisfiability

### Class: `Matching`

```text
Matching(graph, *, perfect=False, maximize=True)
```

Select edges of maximum total weight that share no node. The graph may be bipartite or general.

| Parameter | Type | Contract |
| --- | --- | --- |
| `graph` | [graph](#graph-inputs) | With the default weight of 1, the number of matched pairs is maximized. |
| `perfect` | `bool` | `True` requires every node to be matched. |
| `maximize` | `bool` | `False` minimizes the total weight. Combine it with `perfect=True`: without that requirement, selecting no edge is optimal whenever the weights are non-negative. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `MatchingSolution`, whose `matching: list[tuple]` holds the selected edges.

```python
from qpiai_opt.opt_templates import Matching

problem = Matching([("a", "b", 4), ("b", "c", 6), ("c", "d", 5), ("d", "a", 2)])
solution = problem.solve(client=client)

print(solution.matching)  # [('a', 'b'), ('c', 'd')]
print(solution.objective)  # 9.0
```

### Class: `HypergraphMatching`

```text
HypergraphMatching(hyperedges, weights=None, *, affinities=None)
```

Select hyperedges of maximum total weight that share no vertex. In multidimensional matching, each hyperedge takes one vertex from each of several sets.

| Parameter | Type | Contract |
| --- | --- | --- |
| `hyperedges` | iterable of vertex collections | Vertices of each hyperedge, at least one. |
| `weights` | one value per hyperedge or `None` | `None` gives each hyperedge weight 1. |
| `affinities` | mapping or `None` | Tuple of at least two hyperedge indices to the value added when all of them are selected. |

Formulations: `MILP` (default), `HUBO`, `QUBO`, `ISING`.

Returns `MatchingSolution`, whose `matching: list[tuple]` holds the selected hyperedges.

```python
from qpiai_opt.opt_templates import HypergraphMatching

problem = HypergraphMatching(
    [("a1", "b1", "c1"), ("a1", "b2", "c2"), ("a2", "b2", "c2"), ("a2", "b1", "c1")],
    weights=[5, 4, 3, 1],
)
solution = problem.solve(client=client)

print(solution.matching)  # [('a1', 'b1', 'c1'), ('a2', 'b2', 'c2')]
print(solution.objective)  # 8.0
```

### Class: `MaxSAT`

```text
MaxSAT(clauses, weights=None)
```

Satisfy every hard clause while the unsatisfied soft clauses have minimum total weight.

| Parameter | Type | Contract |
| --- | --- | --- |
| `clauses` | iterable of integer collections | Literals in DIMACS notation: `3` is variable 3 and `-3` its negation. Empty clauses and zero are rejected. |
| `weights` | one entry per clause or `None` | Positive weight of a soft clause, or `None` for a hard clause. Without `weights`, every clause is soft with weight 1. |

Formulations: `MILP` (default), `HUBO`, `QUBO`, `ISING`. The QUBO, HUBO, and ISING formulations accept at most 20 positive literals per clause.

Returns `SatisfiabilitySolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `assignment` | `dict[int, bool]` | Truth value of each variable. |
| `unsatisfied` | `list[int]` | Indices of the unsatisfied clauses. An unsatisfied hard clause is also a violation. |

```python
from qpiai_opt.opt_templates import MaxSAT

problem = MaxSAT([[1, 2], [-1, 3], [-2], [-3]], weights=[None, None, 2, 5])
solution = problem.solve(client=client)

print(solution.assignment)  # {1: False, 2: True, 3: False}
print(solution.unsatisfied)  # [2]
print(solution.objective)  # 2.0
```

## Scheduling

### Class: `JobShop`

```text
JobShop(jobs, *, setup_times=None)
```

Schedule jobs on machines to minimize the makespan, which is the time at which the last operation ends. The operations of a job run in the order given, a machine processes one operation at a time, and an operation runs without interruption.

| Parameter | Type | Contract |
| --- | --- | --- |
| `jobs` | sequence of operation sequences | Each operation is `(machine, time)`, or `{machine: time}` listing every machine able to perform it. Machines are labels and times are non-negative. At least one job is required, and each job needs an operation. |
| `setup_times` | mapping or `None` | Machine to a jobs × jobs array of non-negative times. Entry `[a][b]` is the changeover needed when an operation of job `b` directly follows one of job `a`. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`. The QUBO, HUBO, and ISING formulations index time in whole units and require integer processing and setup times. They also require positive processing times on a machine whose setup times violate $s_{ac}\le s_{ab}+p_b+s_{bc}$, where $p_b$ is the shortest processing time of job $b$ on that machine.

Returns `ScheduleSolution`, whose `objective` is the makespan and whose `schedule: list[list[tuple]]` lists the operations of each job as `(machine, start, end)`.

```python
from qpiai_opt.opt_templates import JobShop

problem = JobShop([
    [("lathe", 3), ("mill", 2)],
    [("mill", 4), ("lathe", 1)],
])
solution = problem.solve(client=client)

print(solution.objective)  # 6.0
print(solution.schedule)  # [[('lathe', 0.0, 3.0), ('mill', 4.0, 6.0)], [('mill', 0.0, 4.0), ('lathe', 4.0, 5.0)]]
```

## Routing

### Class: `TravelingSalesman`

```text
TravelingSalesman(distances, *, cycle=True, start=None, end=None, clusters=None, precedence=None)
```

Find the shortest tour or path that visits every node, or one node of every cluster.

| Parameter | Type | Contract |
| --- | --- | --- |
| `distances` | nodes × nodes array | Cost of travelling from the row node to the column node. It may be asymmetric, and `inf` forbids the move. The diagonal is ignored. |
| `cycle` | `bool` | `True` returns to the first node. `False` finds an open path. |
| `start` | `int` or `None` | First node. |
| `end` | `int` or `None` | Last node. Accepted only with `cycle=False`. |
| `clusters` | iterable of node collections or `None` | Disjoint, non-empty groups that together contain every node. One node of each group is visited. |
| `precedence` | iterable of `(a, b)` or `None` | Node `a` is visited before node `b`. In a tour, the order is counted from `start`, or from node 0 without `start`. Cannot be combined with `clusters`. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `TourSolution`, whose `tour: list[int]` lists the visited nodes in order. A closed tour does not repeat its first node at the end.

```python
from qpiai_opt.opt_templates import TravelingSalesman

distances = [[0, 2, 9, 10], [1, 0, 6, 4], [15, 7, 0, 8], [6, 3, 12, 0]]
problem = TravelingSalesman(distances, start=0)
solution = problem.solve(client=client)

print(solution.tour)  # [0, 2, 3, 1]
print(solution.objective)  # 21.0
```

### Class: `VehicleRouting`

```text
VehicleRouting(
    distances,
    demands,
    capacities,
    *,
    depots=0,
    vehicle_costs=None,
    time_windows=None,
    service_times=None,
    travel_times=None,
    pickups_deliveries=None,
    energy=None,
    battery_capacity=None,
    stations=None,
    charging_rate=0.0,
)
```

Serve every customer exactly once with vehicles that start and end at their depots, at minimum travel and vehicle cost. Customers are all nodes other than depots and charging stations.

| Parameter | Type | Contract |
| --- | --- | --- |
| `distances` | nodes × nodes array | Travel cost from the row node to the column node. `inf` forbids the move. |
| `demands` | one value per node | Non-negative amount delivered to the node. Must be 0 at depots and stations. |
| `capacities` | one value per vehicle | Non-negative capacity. At least one vehicle is required. |
| `depots` | `int` or one `int` per vehicle | Depot node. |
| `vehicle_costs` | one value per vehicle or `None` | Cost charged when the vehicle is used. `None` is zero. |
| `time_windows` | nodes × 2 array or `None` | Earliest and latest start of service at each node. The earliest time must be finite, and the latest may be `inf`. At a depot, the window bounds the departure and return of its vehicles. |
| `service_times` | one value per node or `None` | Non-negative duration of service, applied with `time_windows`. `None` is zero. |
| `travel_times` | nodes × nodes array or `None` | Non-negative duration of the move, applied with `time_windows`, where `inf` forbids the move. `None` uses `distances`, which must then be non-negative. |
| `pickups_deliveries` | iterable of `(pickup, delivery, quantity)` or `None` | Non-negative quantity collected at one customer and delivered to another by the same vehicle, in that order. A node appears in at most one request. |
| `energy` | nodes × nodes array or `None` | Non-negative energy used by the move. `inf` forbids the move. |
| `battery_capacity` | number, or one value per vehicle | Non-negative energy available at departure and after each charge. Required with `energy` and rejected without it. |
| `stations` | iterable of nodes or `None` | Charging nodes, each visited at most once. Add a copy of the node for each further visit. Requires `energy`. |
| `charging_rate` | `float` | Non-negative time needed to charge one unit of energy. A charge always fills the battery. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`. The QUBO, HUBO, and ISING formulations do not accept `time_windows`, `pickups_deliveries`, or `energy`.

Returns `RoutingSolution`, whose `routes: list[list[int]]` lists the nodes each vehicle visits between leaving its depot and returning. An unused vehicle has an empty route.

```python
from qpiai_opt.opt_templates import VehicleRouting

distances = [[0, 4, 5, 6], [4, 0, 2, 7], [5, 2, 0, 8], [6, 7, 8, 0]]
problem = VehicleRouting(distances, demands=[0, 3, 4, 5], capacities=[8, 6])
solution = problem.solve(client=client)

print(solution.routes)  # [[1, 2], [3]]
print(solution.objective)  # 23.0
```

## Network flow and design

These classes build linear or mixed-integer linear models and have no binary formulation. `MinimumCostFlow`, `MulticommodityFlow`, and `NetworkDesign` read named edge attributes, so their edge lists hold `(u, v)` or `(u, v, {attribute: value})`.

### Class: `MinimumCostFlow`

```text
MinimumCostFlow(graph, supplies)
```

Send flow from supply nodes to demand nodes through a directed network at minimum cost.

```latex
$$
\min_f\sum_{e}c_ef_e,\qquad \sum_{e\in\delta^+(v)}f_e-\sum_{e\in\delta^-(v)}f_e=s_v\ \ \forall v,\quad 0\le f_e\le u_e
$$
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `graph` | [graph](#graph-inputs) | Attribute `weight` is the cost $c_e$ of one unit of flow, default 0. `capacity` is the non-negative limit $u_e$, default unlimited. The pairs of an edge list are directed from `u` to `v`. |
| `supplies` | mapping | Node to net supply $s_v$, negative for a demand. Nodes not listed have supply 0. The supplies must sum to zero. |

Formulations: `LP` (default), `MILP`. The MILP formulation requires integer flows. The LP has an integer optimum when all supplies and capacities are integers.

Returns `FlowSolution`, whose `flows: dict` maps each arc that carries flow to its amount.

```python
from qpiai_opt.opt_templates import MinimumCostFlow

problem = MinimumCostFlow(
    [
        ("plant", "hub", {"weight": 2, "capacity": 10}),
        ("plant", "store", {"weight": 6}),
        ("hub", "store", {"weight": 1, "capacity": 8}),
    ],
    supplies={"plant": 12, "store": -12},
)
solution = problem.solve(client=client)

print(solution.flows)  # {('plant', 'hub'): 8.0, ('plant', 'store'): 4.0, ('hub', 'store'): 8.0}
print(solution.objective)  # 48.0
```

### Class: `MulticommodityFlow`

```text
MulticommodityFlow(graph, commodities)
```

Route several commodities through one directed network at minimum cost. The commodities share the capacity of each arc.

| Parameter | Type | Contract |
| --- | --- | --- |
| `graph` | [graph](#graph-inputs) | Attributes `weight` and `capacity` as in `MinimumCostFlow`. The capacity limits the sum over all commodities. |
| `commodities` | iterable of `(source, sink, demand)` | Non-negative amount to send from source to sink. |

Formulations: `LP` (default), `MILP`. The MILP formulation requires integer flows.

Returns `FlowSolution`, whose `flows: dict[int, dict]` maps each commodity index to the flow on each arc it uses.

```python
from qpiai_opt.opt_templates import MulticommodityFlow

problem = MulticommodityFlow(
    [
        ("a", "b", {"weight": 1, "capacity": 5}),
        ("b", "c", {"weight": 1, "capacity": 5}),
        ("a", "c", {"weight": 4}),
    ],
    commodities=[("a", "c", 4), ("a", "b", 3)],
)
solution = problem.solve(client=client)

print(solution.flows)  # {0: {('a', 'b'): 2.0, ('b', 'c'): 2.0, ('a', 'c'): 2.0}, 1: {('a', 'b'): 3.0}}
print(solution.objective)  # 15.0
```

### Class: `MinimumSpanningTree`

```text
MinimumSpanningTree(graph)
```

Select edges of minimum total weight that connect all nodes without a cycle. For a disconnected graph, the result is one tree per connected component. `graph` is a [graph](#graph-inputs).

Formulation: `MILP`.

Returns `TreeSolution`, whose `edges: list[tuple]` holds the selected edges.

```python
from qpiai_opt.opt_templates import MinimumSpanningTree

problem = MinimumSpanningTree([("a", "b", 1), ("b", "c", 2), ("a", "c", 4), ("c", "d", 3)])
solution = problem.solve(client=client)

print(solution.edges)  # [('a', 'b'), ('b', 'c'), ('c', 'd')]
print(solution.objective)  # 6.0
```

### Class: `SteinerTree`

```text
SteinerTree(graph, terminals)
```

Select edges of minimum total weight that connect the terminals. The tree may pass through other nodes.

| Parameter | Type | Contract |
| --- | --- | --- |
| `graph` | [graph](#graph-inputs) | Edge weights must be non-negative. |
| `terminals` | iterable of nodes | One or more nodes of the graph, all in the same connected component. |

Formulation: `MILP`.

Returns `SteinerSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `edges` | `list[tuple]` | Selected edges. |
| `steiner_nodes` | `list` | Nodes of the tree that are not terminals. |

```python
from qpiai_opt.opt_templates import SteinerTree

problem = SteinerTree(
    [("a", "s", 1), ("b", "s", 1), ("c", "s", 1), ("a", "b", 3), ("b", "c", 3)],
    terminals=["a", "b", "c"],
)
solution = problem.solve(client=client)

print(solution.edges)  # [('a', 's'), ('b', 's'), ('c', 's')]
print(solution.steiner_nodes)  # ['s']
print(solution.objective)  # 3.0
```

### Class: `RectilinearSteinerTree`

```text
RectilinearSteinerTree(points)
```

Connect points in the plane with horizontal and vertical segments of minimum total length. The model is built on the Hanan grid of the points, which contains an optimal tree. `points` is a non-empty iterable of finite `(x, y)` pairs.

Formulation: `MILP`.

Returns `SteinerSolution`, with the fields of `SteinerTree`. Nodes are `(x, y)` tuples of `float`.

```python
from qpiai_opt.opt_templates import RectilinearSteinerTree

problem = RectilinearSteinerTree([(0, 1), (2, 1), (1, 0), (1, 2)])
solution = problem.solve(client=client)

print(solution.steiner_nodes)  # [(1.0, 1.0)]
print(solution.objective)  # 4.0
```

### Class: `NetworkDesign`

```text
NetworkDesign(graph, *, demands=None, connectivity=None)
```

Choose the edges to build so that all demands can be routed and all connectivity requirements hold, at minimum construction and routing cost.

| Parameter | Type | Contract |
| --- | --- | --- |
| `graph` | [graph](#graph-inputs) | Attribute `fixed_cost` is paid when the edge is built, default 0. `weight` is the cost of one unit of flow, default 0. `capacity` is the non-negative limit on the total flow, default unlimited. Edges are undirected unless the input is a directed NetworkX graph. |
| `demands` | iterable of `(source, sink, amount)` or `None` | Non-negative flows between nodes of the graph. |
| `connectivity` | iterable of `(u, v, k)` or `None` | Number of edge-disjoint paths that the built network must contain between two nodes, a non-negative integer. |

Formulation: `MILP`.

Returns `NetworkDesignSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `edges` | `list[tuple]` | Built edges. |
| `flows` | `dict[int, dict]` | Flow of each demand on each arc it uses, by demand index. |

```python
from qpiai_opt.opt_templates import NetworkDesign

problem = NetworkDesign(
    [
        ("a", "b", {"fixed_cost": 5, "weight": 1, "capacity": 10}),
        ("b", "c", {"fixed_cost": 5, "weight": 1, "capacity": 10}),
        ("a", "c", {"fixed_cost": 14, "weight": 1, "capacity": 10}),
    ],
    demands=[("a", "c", 2)],
)
solution = problem.solve(client=client)

print(solution.edges)  # [('a', 'b'), ('b', 'c')]
print(solution.flows)  # {0: {('a', 'b'): 2.0, ('b', 'c'): 2.0}}
print(solution.objective)  # 14.0
```
