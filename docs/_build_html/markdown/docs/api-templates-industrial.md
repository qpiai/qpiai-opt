# Industrial template API reference

Classes for optimization problems in logistics, manufacturing, energy, electronic design, computing, communications, sensing, and materials, imported from `qpiai_opt.opt_templates`. All of them provide [`to_model()`, `solve()`, `interpret()`, and `formulations`](api-templates.md#common-interface), return a [`Solution`](api-templates.md#class-solution), and follow the shared [input conventions](api-templates.md#input-conventions).

```python
import os

from qpiai_opt.opt_solvers import Client

client = Client(api_key=os.environ["QPIAI_OPT_API_KEY"])
```

The examples below use this client and solve locally, which consumes no platform credits.

Parameters described as a mapping of fields accept only the fields listed. An unknown field raises `ValueError`. Costs, times, distances, and quantities may use any units, provided they are consistent across the arguments of one problem.

## Evaluating an existing plan

Nine classes have a method `evaluate()` that scores a decision made elsewhere, such as the plan currently in operation. It performs no solve. The return value is the solution class of the template, with the objective of the plan and one entry in `violations` for each requirement it breaks. The optional `result` argument is stored in the `result` field of the solution. The class sections give the remaining arguments.

## Logistics and supply chain

### Class: `CargoAcceptanceOptimization`

```text
CargoAcceptanceOptimization(
    revenues,
    quantities,
    capacities,
    *,
    legs=None,
    mandatory=None,
    incompatible=None,
    allowed=None,
)
```

Accept cargo bookings and allocate them to compartments to maximize revenue.

| Parameter | Type | Contract |
| --- | --- | --- |
| `revenues` | one value per booking | Revenue earned when the booking is accepted. |
| `quantities` | one value per booking, or bookings × dimensions array | Non-negative size of the booking in each capacity dimension, such as weight and volume. |
| `capacities` | one value per compartment, or compartments × dimensions array | Non-negative capacity of the compartment. With several dimensions, a one-dimensional array describes a single compartment. |
| `legs` | one collection per booking or `None` | Labels of the route legs on which the booking is on board, at least one. Capacities apply to each leg separately. `None` places all bookings on one leg. |
| `mandatory` | iterable of booking indices or `None` | Bookings that must be accepted. Each must fit an allowed compartment. |
| `incompatible` | iterable of index pairs or `None` | Bookings that may not share a compartment on a common leg. |
| `allowed` | bookings × compartments array of 0/1 or `bool`, or `None` | Compartments each booking may use. `None` allows all. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `CargoSolution`, whose `accepted: dict[int, int]` maps each accepted booking to its compartment.

```python
from qpiai_opt.opt_templates import CargoAcceptanceOptimization

problem = CargoAcceptanceOptimization(
    revenues=[900, 700, 600, 400],
    quantities=[[5, 10], [4, 6], [3, 8], [2, 3]],  # tonnes, cubic metres
    capacities=[[7, 14], [5, 9]],  # forward hold, aft hold
    incompatible=[(0, 3)],
)
solution = problem.solve(client=client)

print(sorted(solution.accepted))  # [1, 2, 3]
print(solution.objective)  # 1700.0
```

### Class: `FleetDistributionOptimization`

```text
FleetDistributionOptimization(distances, orders, fleet, *, travel_times=None, unserved_cost=None)
```

Deliver orders from depots with a fleet of mixed vehicle types at minimum cost.

| Parameter | Type | Contract |
| --- | --- | --- |
| `distances` | locations × locations array | Non-negative distance from the row location to the column location. `inf` means there is no road. |
| `orders` | mapping | Location index to the order quantity or to a mapping of order fields. A depot cannot have an order. |
| `fleet` | mapping | Vehicle type to a mapping of vehicle fields. At least one type is required. |
| `travel_times` | locations × locations array or `None` | Non-negative driving time, finite wherever there is a road. `None` uses `distances`. |
| `unserved_cost` | `float` or `None` | Non-negative cost of leaving an order unserved. `None` requires every order to be delivered, except those that set their own `unserved_cost`. |

Order fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `quantity` | 0 | Non-negative amount, or a mapping from capacity dimension to amount. |
| `time_window` | none | `(earliest, latest)` start of service. The earliest time must be finite. |
| `service_time` | 0 | Duration of service. |
| `vehicle_types` | all | Vehicle types that may serve the order. |
| `unserved_cost` | argument `unserved_cost` | Cost of leaving this order unserved. |

Vehicle fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `count` | 1 | Number of vehicles of the type. |
| `capacity` | unlimited | Load limit, or a mapping from dimension to limit. Dimensions not listed are unlimited. |
| `fixed_cost` | 0 | Cost of each vehicle used. |
| `cost_per_distance` | 1 | Cost of one unit of distance. |
| `cost_per_time` | 0 | Cost of one unit of time between departure and return. |
| `depot` | 0 | Location index at which the vehicle starts and ends. |
| `shift` | `(0, inf)` | Earliest departure and latest return. |
| `max_distance` | unlimited | Maximum total distance travelled, including the return to the depot. |
| `max_duration` | unlimited | Maximum time from departure to return, including driving, service, and required waiting. |

Order quantities and vehicle capacities must either all be numbers or all be mappings. Each vehicle leaves as late as its windows allow, so that waiting time is not charged unnecessarily.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`. The QUBO, HUBO, and ISING formulations do not accept latest service times, shift ends, `max_distance`, `max_duration`, or `cost_per_time`.

Returns `FleetSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `routes` | `dict[tuple, list[int]]` | Order locations served by each used vehicle, in sequence. Keys are `(vehicle type, index)`. |
| `unserved` | `list[int]` | Locations of the orders left unserved. |

```python
from qpiai_opt.opt_templates import FleetDistributionOptimization

distances = [[0, 10, 12, 20], [10, 0, 5, 15], [12, 5, 0, 14], [20, 15, 14, 0]]
problem = FleetDistributionOptimization(
    distances,
    orders={1: 4, 2: 3, 3: {"quantity": 5, "time_window": (0, 40)}},
    fleet={
        "van": {"count": 2, "capacity": 7, "fixed_cost": 20},
        "truck": {"capacity": 12, "fixed_cost": 45, "cost_per_distance": 1.5},
    },
)
solution = problem.solve(client=client)

print(solution.routes)  # {('van', 0): [3], ('van', 1): [1, 2]}
print(solution.unserved)  # []
print(solution.objective)  # 107.0
```

#### Method: `evaluate`

```text
evaluate(routes, result=None)
```

`routes` holds one list of order locations per vehicle, in the order of `fleet` with each type repeated `count` times. Trailing vehicles may be omitted. The method returns a `FleetSolution` with the route cost and any violations. Both route limits include equality and use the supplied distance and time values. Pass a solver result as `result` to attach it to the returned solution.

### Class: `SupplyChainNetworkDesign`

```text
SupplyChainNetworkDesign(
    lanes,
    demands,
    *,
    supplies=None,
    supply_costs=None,
    facilities=None,
    min_open=None,
    max_open=None,
    single_sourcing=False,
    unmet_cost=None,
)
```

Choose facilities and shipments that serve customer demand through a multi-stage network at minimum cost. The cost covers facilities, handling, lanes, transport, supply, and unmet demand.

| Parameter | Type | Contract |
| --- | --- | --- |
| `lanes` | iterable | Transport links `(origin, destination)` or `(origin, destination, fields)`. |
| `demands` | mapping | Customer to demand. Use a number for every customer with one product, or a mapping from product to quantity for every customer. |
| `supplies` | mapping or `None` | Source node to the quantity available, as a mapping from product to quantity or as one number shared by all products. |
| `supply_costs` | mapping or `None` | Source node to the non-negative cost per unit supplied, as a number or a mapping from product to cost. Each node must appear in `supplies`. |
| `facilities` | mapping or `None` | Candidate site to a mapping of facility fields. A site cannot have demand. |
| `min_open`, `max_open` | `int` or `None` | Limits on the number of open facilities. |
| `single_sourcing` | `bool` | `True` requires each customer to receive all its products over one lane or from its own supply. |
| `unmet_cost` | `float` or `None` | Non-negative cost per unit of demand left unserved. `None` requires all demand to be met. |

Lane fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `cost` | 0 | Non-negative cost per unit shipped, as a number or a mapping from product to cost. |
| `capacity` | unlimited | Limit on the total units of all products. |
| `fixed_cost` | 0 | Non-negative cost charged when the lane is used. |

Facility fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `fixed_cost` | 0 | Cost of opening the facility. |
| `capacity` | unlimited | Throughput limit. |
| `sizes` | none | List of `(capacity, fixed_cost)` options, of which at most one is chosen. Replaces `capacity` and `fixed_cost`. |
| `handling_cost` | 0 | Non-negative cost per unit of throughput. |
| `min_throughput` | 0 | Least throughput when open. Shipments may not circulate to reach it. |
| `usage` | 1 | Capacity taken by one unit, as a number or a mapping from product to amount. Applies to `capacity` and `min_throughput`. |
| `existing` | `False` | `True` keeps the facility open. |

The throughput of a facility is everything it receives plus its own supply. A closed facility handles no flow and provides no supply. Flow is conserved at every node that is neither a source nor a customer.

Formulation: `MILP`.

Returns `SupplyChainSolution`. With a single product, the product is omitted from the keys of `flows` and `unmet`.

| Field | Type | Meaning |
| --- | --- | --- |
| `facilities` | `dict` | Capacity of each open facility. |
| `flows` | `dict[tuple, float]` | Quantity shipped, by `(origin, destination, product)`. |
| `lanes` | `list[tuple]` | Used lanes that have a fixed cost. |
| `unmet` | `dict` | Demand left unserved, by `(customer, product)`. |

```python
from qpiai_opt.opt_templates import SupplyChainNetworkDesign

problem = SupplyChainNetworkDesign(
    lanes=[
        ("plant", "east", {"cost": 2}),
        ("plant", "west", {"cost": 3}),
        ("east", "c1", {"cost": 1}),
        ("east", "c2", {"cost": 4}),
        ("west", "c2", {"cost": 1}),
    ],
    demands={"c1": 40, "c2": 30},
    supplies={"plant": 100},
    facilities={
        "east": {"fixed_cost": 100, "capacity": 80},
        "west": {"fixed_cost": 90, "capacity": 80},
    },
)
solution = problem.solve(client=client)

print(solution.facilities)  # {'east': 80.0}
print(solution.flows)  # {('plant', 'east'): 70.0, ('east', 'c1'): 40.0, ('east', 'c2'): 30.0}
print(solution.objective)  # 400.0
```

#### Method: `evaluate`

```text
evaluate(sizes, flow, draw, result=None)
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `sizes` | one entry per facility | Index of the chosen size, 0 for a facility without `sizes`, or `None` for a closed facility. |
| `flow` | lanes × products array | Quantity shipped on each lane. |
| `draw` | nodes × products array | Quantity taken from the supply of each node. |

Rows and columns follow the attributes `nodes` and `products` of the problem. Facilities and lanes keep their input order.

## Manufacturing and production

### Class: `CuttingStockOptimization`

```text
CuttingStockOptimization(
    lengths,
    demands,
    stock_lengths,
    *,
    stock_costs=None,
    stock_available=None,
    kerf=0.0,
)
```

Cut pieces from bars, rolls, or boards of stock length to meet demand at minimum stock cost. Cutting more pieces than demanded is allowed.

| Parameter | Type | Contract |
| --- | --- | --- |
| `lengths` | mapping or one value per piece type | Positive length of each piece type. Mapping keys become the piece labels, and positions are used otherwise. |
| `demands` | mapping or one value per piece type | Non-negative whole number of pieces required. |
| `stock_lengths` | number, mapping, or one value per stock type | Positive length of each stock type, labelled in the same way. |
| `stock_costs` | number, mapping, one value per stock type, or `None` | Non-negative cost of one stock item. `None` uses 1 for a single stock type, which minimizes the number of items, and the stock length for several types, which minimizes material. |
| `stock_available` | number, mapping, one value per stock type, or `None` | Whole number of items available of each type, or `inf`. `None` is unlimited. |
| `kerf` | `float` | Non-negative length lost between adjacent pieces. No loss occurs after the last piece of an item. |

A demanded piece longer than every stock length raises `ValueError`.

Formulation: `MILP`.

Returns `CuttingSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `patterns` | `list[tuple]` | Entries `(stock, pieces, count)`: `count` items of type `stock` are each cut into the listed `pieces`. |
| `rolls` | `dict` | Number of items used of each stock type. |
| `trim` | `float` | Total stock length left over. |

```python
from qpiai_opt.opt_templates import CuttingStockOptimization

problem = CuttingStockOptimization(
    lengths={"rail": 45, "post": 36, "brace": 31},
    demands={"rail": 2, "post": 2, "brace": 1},
    stock_lengths=100,
)
solution = problem.solve(client=client)

print(solution.objective)  # 3.0
print(solution.rolls)  # {0: 3}
print(solution.trim)  # 107.0
```

### Class: `FacilityLayoutOptimization`

```text
FacilityLayoutOptimization(
    flows,
    locations=None,
    *,
    distances=None,
    metric='rectilinear',
    handling_costs=1.0,
    placement_costs=None,
    fixed=None,
    current_layout=None,
    relocation_costs=0.0,
)
```

Place machines or departments at distinct candidate locations to minimize material-handling, placement, and relocation cost.

```latex
$$
\min_\pi\ \sum_{i,j}h_{ij}\,f_{ij}\,d_{\pi(i)\pi(j)}+\sum_i c_{i\pi(i)}+\sum_{i:\,\pi(i)\ne\pi_0(i)}r_i
$$
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `flows` | facilities × facilities array | Non-negative material flow $f_{ij}$. |
| `locations` | locations × coordinates array | Coordinates of the candidate locations. |
| `distances` | locations × locations array | Non-negative distances $d_{kl}$. |
| `metric` | `str` | Distance between coordinates: `"rectilinear"` or `"euclidean"`. |
| `handling_costs` | number or facilities × facilities array | Non-negative cost $h_{ij}$ of one unit of flow over one unit of distance. |
| `placement_costs` | facilities × locations array or `None` | Cost $c_{ik}$ of placing the facility at the location. `inf` forbids the location. |
| `fixed` | mapping or `None` | Facility index to its required location index. |
| `current_layout` | mapping or `None` | Facility index to its present location index $\pi_0(i)$. |
| `relocation_costs` | number or one value per facility | Non-negative cost $r_i$ of moving the facility away from its present location. Requires `current_layout`. |

Give either `locations` or `distances`.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `LayoutSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `layout` | `dict[int, int]` | Location of each facility. |
| `handling_cost` | `float` | Material-handling cost. |
| `placement_cost` | `float` | Placement and relocation cost. |

```python
from qpiai_opt.opt_templates import FacilityLayoutOptimization

problem = FacilityLayoutOptimization(
    flows=[[0, 30, 5], [0, 0, 20], [0, 0, 0]],
    locations=[(0, 0), (10, 0), (30, 0)],
    fixed={0: 0},
)
solution = problem.solve(client=client)

print(solution.layout)  # {0: 0, 1: 1, 2: 2}
print(solution.handling_cost)  # 850.0
```

### Class: `MachiningToolPathOptimization`

```text
MachiningToolPathOptimization(
    points,
    *,
    home=None,
    motion='chebyshev',
    axis_speeds=1.0,
    return_home=True,
    tools=None,
    tool_change_time=0.0,
    tool_order=None,
)
```

Order the points that a machine visits to minimize cycle time, which is the sum of travel and tool-change time.

| Parameter | Type | Contract |
| --- | --- | --- |
| `points` | points × axes array | Coordinates, at least one point. |
| `home` | one value per axis or `None` | Starting position. `None` is the origin. |
| `motion` | `str` | `"chebyshev"` moves all axes at once, so the slowest axis sets the time. `"rectilinear"` moves one axis at a time. `"euclidean"` follows a straight line at one feed rate. |
| `axis_speeds` | number or one value per axis | Positive speed. Euclidean motion requires the same speed for every axis. |
| `return_home` | `bool` | `True` ends the path at `home`. |
| `tools` | one label per point or `None` | Tool required at the point. |
| `tool_change_time` | `float` | Non-negative time added when consecutive points use different tools. |
| `tool_order` | iterable of tools or `None` | Order in which tools are used. All points of one tool are completed before the next. Requires `tools` and must include every tool in use. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `ToolPathSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `sequence` | `list[int]` | Point indices in machining order. |
| `travel_time` | `float` | Positioning time. |
| `tool_changes` | `int` | Number of tool changes between points. |

```python
from qpiai_opt.opt_templates import MachiningToolPathOptimization

problem = MachiningToolPathOptimization(
    [(10, 0), (10, 10), (0, 10), (20, 5)],
    axis_speeds=10.0,
    tools=["drill", "drill", "tap", "tap"],
    tool_change_time=2.0,
)
solution = problem.solve(client=client)

print(solution.travel_time)  # 6.0
print(solution.tool_changes)  # 1
print(solution.objective)  # 8.0
```

### Class: `ManufacturingOperationSequencing`

```text
ManufacturingOperationSequencing(
    operations,
    *,
    precedence=None,
    families=None,
    setup_times=None,
    release_times=None,
    due_dates=None,
    weights=None,
    objective='makespan',
)
```

Assign operations to machines and sequence them subject to precedence relations. A machine processes one operation at a time, without interruption.

| Parameter | Type | Contract |
| --- | --- | --- |
| `operations` | mapping | Operation to `(machine, time)`, or to `{machine: time}` listing every machine able to perform it. Times are non-negative. |
| `precedence` | iterable or `None` | Relations `(before, after)` or `(before, after, lag)`. The non-negative `lag` is the least time between the end of `before` and the start of `after`. The relations must form an acyclic network. |
| `families` | mapping or `None` | Operation to its setup family. An operation not listed forms its own family. |
| `setup_times` | mapping or `None` | `setup_times[machine][a][b]` is the non-negative changeover time between consecutive operations of families `a` and `b`. Missing entries are 0. |
| `release_times` | mapping or `None` | Operation to its earliest start. Missing entries are 0. |
| `due_dates` | mapping or `None` | Operation to its due date. Required by `"weighted_tardiness"`. |
| `weights` | mapping or `None` | Operation to its non-negative weight in the objective. |
| `objective` | `str` | One of the values in the next table. |

| `objective` | Minimized quantity | Weights |
| --- | --- | --- |
| `"makespan"` | Largest completion time | Not used |
| `"weighted_tardiness"` | Weighted sum of $\max(0, C_i-d_i)$ over operations with a due date | 1 for operations not listed |
| `"weighted_completion_time"` | Weighted sum of completion times $C_i$ | Without `weights`, 1 for operations that have no successor and 0 for the others. With `weights`, 0 for operations not listed. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`. The QUBO, HUBO, and ISING formulations index time in whole units and require integer processing, setup, release, and lag times. They also require positive processing times on machines whose setup times violate the triangle inequality, as described for [`JobShop`](api-templates.md#class-jobshop).

Returns `SequencingSolution`, whose `schedule: dict` maps each operation to `(machine, start, end)`.

```python
from qpiai_opt.opt_templates import ManufacturingOperationSequencing

problem = ManufacturingOperationSequencing(
    {"cut": ("saw", 3), "weld": ("welder", 4), "paint": {"booth-1": 2, "booth-2": 3}},
    precedence=[("cut", "weld"), ("weld", "paint", 1)],
)
solution = problem.solve(client=client)

print(solution.schedule)  # {'cut': ('saw', 0.0, 3.0), 'weld': ('welder', 3.0, 7.0), 'paint': ('booth-1', 8.0, 10.0)}
print(solution.objective)  # 10.0
```

### Class: `MaterialBlendingOptimization`

```text
MaterialBlendingOptimization(ingredients, products)
```

Blend ingredients into products that meet their specifications at minimum cost, net of product revenue. Property values blend as averages weighted by amount.

Both parameters are non-empty mappings from a name to a mapping of fields.

Fields of `ingredients`:

| Field | Default | Meaning |
| --- | --- | --- |
| `cost` | 0 | Cost of one unit. |
| `available` | unlimited | Largest total amount used. |
| `composition` | empty | Mapping from property to its value in the ingredient. Missing properties are 0. |
| `min_use` | 0 | Least total amount if the ingredient is used at all. |
| `fixed_cost` | 0 | Cost charged if the ingredient is used at all. A negative value is a credit and requires a positive `min_use`. |

Fields of `products`:

| Field | Default | Meaning |
| --- | --- | --- |
| `quantity` | required | Amount to produce, or a range `(least, most)`. |
| `price` | 0 | Revenue from one unit. |
| `specs` | none | Mapping from property to bounds `(least, most)`. `None` leaves a side open. |
| `shares` | none | Mapping from ingredient to bounds `(least, most)` on its fraction of the product. |
| `max_ingredients` | unlimited | Largest number of ingredients in the product. |
| `min_inclusion` | 0 | Least fraction of an ingredient that is used in the product at all, as one value or a mapping from ingredient to fraction. |

Formulations: `LP` (default), `MILP`. An instance with `min_use`, `fixed_cost`, `max_ingredients`, or `min_inclusion` requires `formulation="MILP"`, and the default LP raises `ValueError` for it. `min_use` and `fixed_cost` then need a finite bound on the amount of the ingredient, from `available` or from the product quantities. `max_ingredients` and `min_inclusion` need a finite largest quantity of the product.

Returns `BlendSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `recipes` | `dict[name, dict]` | Amount of each ingredient used in each product. |
| `quantities` | `dict[name, float]` | Amount of each product. |
| `properties` | `dict[name, dict]` | Blended value of each property in each product, or `nan` for a product with zero quantity. |

```python
from qpiai_opt.opt_templates import MaterialBlendingOptimization

problem = MaterialBlendingOptimization(
    ingredients={
        "corn": {"cost": 0.30, "composition": {"protein": 0.09}},
        "soybean": {"cost": 0.90, "composition": {"protein": 0.45}},
    },
    products={"feed": {"quantity": 100, "specs": {"protein": (0.18, None)}}},
)
solution = problem.solve(client=client)

print({name: round(amount, 6) for name, amount in solution.recipes["feed"].items()})  # {'corn': 75.0, 'soybean': 25.0}
print(solution.quantities)  # {'feed': 100.0}
print(round(solution.objective, 6))  # 45.0
```

#### Method: `evaluate`

```text
evaluate(recipes, result=None)
```

`recipes` maps each product to a mapping from ingredient to amount. Products and ingredients left out have amount 0.

### Class: `ProductionLotSizing`

```text
ProductionLotSizing(
    demand,
    *,
    bom=None,
    capacities=None,
    usage=None,
    setup_times=None,
    setup_costs=0.0,
    production_costs=0.0,
    holding_costs=0.0,
    lead_times=None,
    initial_inventory=None,
    backlog_costs=None,
    overtime_costs=None,
    max_overtime=None,
)
```

Plan production quantities and setups for several items over a horizon of periods. The plan meets demand at minimum setup, production, holding, backlog, and overtime cost, within resource capacities.

| Parameter | Type | Contract |
| --- | --- | --- |
| `demand` | mapping | Item to its non-negative external demand per period. All items need the same number of periods. |
| `bom` | mapping or `None` | Bill of materials: parent item to `{component: quantity per unit}`. Components are consumed in the period in which production of the parent starts. Cycles are rejected. |
| `capacities` | mapping or `None` | Resource to its capacity per period. |
| `usage` | mapping or `None` | `usage[item][resource]` is the capacity used by one unit. |
| `setup_times` | mapping or `None` | `setup_times[item][resource]` is the capacity used by one setup. |
| `setup_costs` | number or mapping | Cost of producing the item in a period. |
| `production_costs` | number or mapping | Cost of one unit produced. |
| `holding_costs` | number or mapping | Cost of one unit in stock at the end of a period. |
| `lead_times` | mapping or `None` | Item to the whole number of periods between the start of production and availability. Missing entries are 0. |
| `initial_inventory` | mapping or `None` | Item to its stock before the first period. Missing entries are 0. |
| `backlog_costs` | number, mapping, or `None` | Cost per unit and period of late delivery. A number allows backlog for every end item, and a mapping for the items listed. End items are those that no other item consumes. All demand is met by the last period. |
| `overtime_costs` | number, mapping, or `None` | Cost of one unit of capacity beyond the limit. A number allows overtime on every resource, and a mapping on the resources listed. |
| `max_overtime` | number, mapping, or `None` | Largest overtime per period. `None` is unlimited. |

All values are non-negative. Item costs are one number for all items or a mapping from item, and each mapping entry, `capacities` entry, and `max_overtime` entry is one number or one value per period. Items missing from a cost mapping cost 0.

Formulation: `MILP`.

Returns `LotSizingSolution`. Every field holds one list per key, with one entry per period.

| Field | Type | Meaning |
| --- | --- | --- |
| `production` | `dict[item, list[float]]` | Quantity whose production starts in the period. |
| `setups` | `dict[item, list[bool]]` | Whether the item is produced in the period. |
| `inventory` | `dict[item, list[float]]` | Stock at the end of the period. |
| `backlog` | `dict[item, list[float]]` | Demand still open at the end of the period, for items that allow backlog. |
| `overtime` | `dict[resource, list[float]]` | Capacity used beyond the limit. |

```python
from qpiai_opt.opt_templates import ProductionLotSizing

problem = ProductionLotSizing(
    {"bike": [20, 30, 40]},
    bom={"bike": {"wheel": 2}},
    capacities={"assembly": 60},
    usage={"bike": {"assembly": 1}},
    setup_costs={"bike": 100, "wheel": 50},
    holding_costs={"bike": 2, "wheel": 0.5},
)
solution = problem.solve(client=client)

print(solution.setups)  # {'bike': [True, False, True], 'wheel': [True, False, True]}
print(solution.inventory["bike"])  # [30.0, 0.0, 0.0]
print(solution.objective)  # 360.0
```

## Energy

### Class: `UnitCommitmentOptimization`

```text
UnitCommitmentOptimization(
    units,
    demand,
    *,
    reserve=0.0,
    shedding_cost=None,
    lines=None,
    slack_bus=None,
    contingencies=None,
    emergency_limits=None,
)
```

Decide which generating units run in each period and how much they produce, at minimum operating cost. A transmission network and protection against single line outages (N-1 security) are optional.

| Parameter | Type | Contract |
| --- | --- | --- |
| `units` | mapping | Unit to a mapping of the fields listed below. |
| `demand` | one value per period, or mapping | Non-negative load. With `lines`, a mapping from bus to the load per period. |
| `reserve` | number or one value per period | Spinning reserve that the unused output of the running units must cover. |
| `shedding_cost` | `float` or `None` | Non-negative cost per unit of unserved load. `None` requires all load to be served. |
| `lines` | iterable or `None` | Lines `(from_bus, to_bus, reactance, limit)` with positive reactance. The network must be connected. Flows follow the DC power-flow approximation. |
| `slack_bus` | bus or `None` | Reference bus of the power-flow model. `None` uses the first bus. |
| `contingencies` | iterable of line indices, `"all"`, or `None` | Line outages after which all flows must stay within the emergency limits. `"all"` covers every outage that leaves the network connected. Naming a line whose outage splits the network raises `ValueError`. |
| `emergency_limits` | one value per line or `None` | Flow limits after an outage. `None` uses the normal limits. |

Fields of `units`:

| Field | Default | Meaning |
| --- | --- | --- |
| `max_output` | required | Largest output when running. |
| `min_output` | 0 | Least output when running. |
| `marginal_cost` | 0 | Cost of one unit of output, or a list of blocks `(size, price)` with non-decreasing prices. The blocks cover the output above `min_output` and must add up to `max_output - min_output`. The minimum output is priced at the first block. |
| `no_load_cost` | 0 | Cost of each running period. |
| `startup_cost`, `shutdown_cost` | 0 | Cost of each start and each stop. |
| `ramp_up`, `ramp_down` | unlimited | Largest increase and decrease of output between consecutive running periods. |
| `startup_ramp`, `shutdown_ramp` | unlimited | Largest output in the first period after a start and in the last period before a stop. Neither may be below `min_output`. |
| `min_up`, `min_down` | 1 | Least number of consecutive periods on and off. |
| `initial_status` | off | Number of periods the unit has been on (positive) or off (negative) before the horizon. The default is a unit that has been off long enough to start. |
| `initial_output` | none | Output before the horizon of a unit that was on. The ramp limits apply to its first period only when this value is given. |
| `bus` | none | Bus of the unit. Required with `lines`. |

Formulation: `MILP`.

Returns `CommitmentSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `commitment` | `dict[unit, list[int]]` | 1 in the periods in which the unit runs, otherwise 0. |
| `output` | `dict[unit, list[float]]` | Output per period. |
| `startups` | `dict[unit, list[int]]` | 1 in the periods in which the unit starts, otherwise 0. |
| `shed` | `list[float]` | Unserved load per period. |
| `flows` | `dict[int, list[float]]` | Flow on each line by period, positive from `from_bus` to `to_bus`. Empty without `lines`. |

```python
from qpiai_opt.opt_templates import UnitCommitmentOptimization

problem = UnitCommitmentOptimization(
    {
        "coal": {"min_output": 50, "max_output": 200, "marginal_cost": 20, "startup_cost": 500,
                 "initial_status": 5},
        "gas": {"min_output": 10, "max_output": 100, "marginal_cost": 45, "startup_cost": 50},
    },
    demand=[150, 240, 180],
    reserve=10,
)
solution = problem.solve(client=client)

print(solution.commitment)  # {'coal': [1, 1, 1], 'gas': [0, 1, 0]}
print(solution.output)  # {'coal': [150.0, 200.0, 180.0], 'gas': [0.0, 40.0, 0.0]}
print(solution.objective)  # 12450.0
```

#### Method: `evaluate`

```text
evaluate(on, out, shed=None, result=None)
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `on` | units × periods array of 0/1 or `bool` | Commitment of each unit, in the order of `units`. |
| `out` | units × periods array | Output of each unit. |
| `shed` | buses × periods array or `None` | Unserved load, in the order of the attribute `buses` of the problem. Without `lines` there is one row. `None` is zero. |

## Electronic design automation

### Class: `InterconnectTopologyOptimization`

```text
InterconnectTopologyOptimization(graph, nets, *, net_widths=None, overflow_cost=None)
```

Route nets through a routing graph at minimum wire, via, and overflow cost. Each net becomes a tree that connects its pins.

| Parameter | Type | Contract |
| --- | --- | --- |
| `graph` | [graph](api-templates.md#graph-inputs) with named attributes | `weight` is the non-negative cost of the edge, default 1. `capacity` is the number of tracks, default unlimited. A nonzero `via` marks a connection between layers. |
| `nets` | mapping or sequence | Pins of each net, as nodes of the graph. Mapping keys become the net labels, and positions are used otherwise. The pins of a net must be connected in the graph. |
| `net_widths` | mapping, one value per net, or `None` | Non-negative number of tracks the net takes on each edge it uses. Missing entries are 1. |
| `overflow_cost` | `float` or `None` | Non-negative cost of each track beyond capacity. `None` makes the capacities hard limits. |

Formulation: `MILP`.

Returns `InterconnectSolution`. Edges are `(u, v)`, or `(u, v, k)` when the graph has parallel edges.

| Field | Type | Meaning |
| --- | --- | --- |
| `routes` | `dict[net, list]` | Edges used by each net. |
| `wirelength` | `float` | Total weight of the edges used, without vias. |
| `vias` | `int` | Number of via edges used. |
| `overflow` | `dict` | Tracks used beyond capacity on each overloaded edge. |

```python
from qpiai_opt.opt_templates import InterconnectTopologyOptimization

problem = InterconnectTopologyOptimization.from_grid(
    3, 3, {"clk": [(0, 0), (2, 0)], "data": [(0, 1), (2, 1)]}, capacities=1
)
solution = problem.solve(client=client)

print(solution.wirelength)  # 4.0
print(solution.vias)  # 0
print(solution.routes["clk"])  # [((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (2, 0, 0))]
```

#### Method: `from_grid`

```text
InterconnectTopologyOptimization.from_grid(
    columns,
    rows,
    nets,
    *,
    layers=1,
    directions=None,
    capacities=1,
    via_cost=1.0,
    via_capacity=None,
    wire_cost=1.0,
    blocked=(),
    net_widths=None,
    overflow_cost=None,
)
```

Class method that builds the routing graph of a layered grid. Nodes are `(x, y, layer)`.

| Parameter | Type | Contract |
| --- | --- | --- |
| `columns`, `rows`, `layers` | `int` | Positive grid dimensions. |
| `nets` | mapping or sequence | Pins of each net as `(x, y, layer)`, or `(x, y)` for layer 0. |
| `directions` | one value per layer or `None` | `"horizontal"`, `"vertical"`, or `"both"`. `None` uses `"both"` for one layer and alternates between horizontal and vertical, starting with horizontal, for several. |
| `capacities` | number or one value per layer | Tracks of each grid edge. |
| `wire_cost`, `via_cost` | `float` | Non-negative cost of moving by one cell and of changing layer. |
| `via_capacity` | `float` or `None` | Tracks available for vias between two layers at one cell. `None` is unlimited. |
| `blocked` | iterable | Cells that cannot be used, as `(x, y, layer)`, or `(x, y)` for all layers. A pin cannot lie in a blocked cell. |
| `net_widths`, `overflow_cost` | | As in the constructor. |

### Class: `LithographyMaskDecomposition`

```text
LithographyMaskDecomposition(
    features,
    min_spacing,
    *,
    masks=2,
    conflict_weight=1.0,
    stitch_weight=0.1,
)
```

Assign layout features to exposure masks for multiple patterning, so that few features on the same mask are closer than the minimum spacing and few features are split between masks.

| Parameter | Type | Contract |
| --- | --- | --- |
| `features` | mapping or sequence | Shape of each feature: one axis-aligned rectangle `(x0, y0, x1, y1)`, or a list of rectangles for a feature that may be split where they touch. |
| `min_spacing` | `float` | Non-negative distance. Rectangles of different features that are closer than this conflict on one mask. |
| `masks` | `int` | Number of masks, at least 2. |
| `conflict_weight` | `float` | Non-negative cost of each remaining conflict. |
| `stitch_weight` | `float` | Non-negative cost of each stitch, where touching rectangles of one feature lie on different masks. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `MaskSolution`, whose `objective` is the weighted sum of conflicts and stitches:

| Field | Type | Meaning |
| --- | --- | --- |
| `masks` | `dict` | Mask of each feature, or the list of masks of its rectangles. |
| `conflicts` | `list[tuple]` | Pairs of features that still conflict. |
| `stitches` | `int` | Number of stitches. |

```python
from qpiai_opt.opt_templates import LithographyMaskDecomposition

problem = LithographyMaskDecomposition(
    {"a": (0, 0, 10, 2), "b": (0, 3, 10, 5), "c": (0, 6, 10, 8)}, min_spacing=2
)
solution = problem.solve(client=client)

print(solution.conflicts)  # []
print(solution.stitches)  # 0
print(solution.objective)  # 0.0
```

#### Method: `from_graph`

```text
LithographyMaskDecomposition.from_graph(
    conflicts,
    stitches=(),
    *,
    masks=2,
    conflict_weight=1.0,
    stitch_weight=0.1,
)
```

Class method that builds the problem from a conflict graph. `conflicts` and `stitches` list pairs `(u, v)` or `(u, v, weight)` of layout fragments. The non-negative `weight` multiplies `conflict_weight` or `stitch_weight` and defaults to 1. Fragments joined by stitches form one feature, labelled by the fragment that appears first in the input.

### Class: `NetlistPartitioning`

```text
NetlistPartitioning(
    nets,
    parts=2,
    *,
    net_weights=None,
    cell_resources=None,
    capacities=None,
    imbalance=0.0,
    fixed=None,
    objective='cut',
)
```

Divide the cells of a netlist into parts within resource limits so that few nets connect different parts.

| Parameter | Type | Contract |
| --- | --- | --- |
| `nets` | mapping or sequence | Cells of each net. Mapping keys become the net labels, and positions are used otherwise. |
| `parts` | `int` | Number of parts $k$, at least 2. |
| `net_weights` | mapping, one value per net, or `None` | Non-negative weight of each net. Missing entries are 1. |
| `cell_resources` | mapping or `None` | Cell to its non-negative resource use, as a number or a vector. Cells not listed use nothing. `None` counts each cell as 1. |
| `capacities` | number, one value per resource, parts × resources array, or `None` | Non-negative capacity of each part. `inf` is unlimited. `None` applies the balance limits below. |
| `imbalance` | `float` | Non-negative tolerance $\epsilon$, used when `capacities` is `None`. |
| `fixed` | mapping or `None` | Cell to its required part, from 0. |
| `objective` | `str` | `"cut"` adds the weight of every net that spans more than one part. `"connectivity"` adds the weight multiplied by the number of parts spanned minus one. |

Without `capacities`, each part holds at most $(1+\epsilon)\lceil W/k\rceil$ of a resource whose uses are all integers with total $W$, and at most $(1+\epsilon)W/k$ of any other resource.

Formulations: `MILP` (default), `QUBO`, `HUBO`, `ISING`. The QUBO, HUBO, and ISING formulations require integer resource use.

Returns `NetlistPartitionSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `partition` | `dict` | Part of each cell. |
| `cut_nets` | `list` | Nets that span more than one part. |

```python
from qpiai_opt.opt_templates import NetlistPartitioning

problem = NetlistPartitioning(
    {"n1": ["a", "b"], "n2": ["b", "c", "d"], "n3": ["c", "d"], "n4": ["a", "b", "c"]}, parts=2,
    fixed={"a": 0},
)
solution = problem.solve(client=client)

print(solution.partition)  # {'a': 0, 'b': 0, 'c': 1, 'd': 1}
print(solution.cut_nets)  # ['n2', 'n4']
print(solution.objective)  # 2.0
```

## Computing and software

### Class: `CapacitatedResourceAssignment`

```text
CapacitatedResourceAssignment(tasks, resources, costs, requirements, capacities)
```

Assign every task to one resource at minimum cost within the capacity of each resource. The mathematical model is that of [`GeneralizedAssignment`](api-templates.md#class-generalizedassignment), with labelled tasks and resources.

| Parameter | Type | Contract |
| --- | --- | --- |
| `tasks`, `resources` | `int` or iterable of distinct labels | A number is equivalent to the labels from 0 to that number minus one. |
| `costs` | resources × tasks array | Cost of the task on the resource. `inf` or `nan` forbids the pair. |
| `requirements` | array | Non-negative capacity used by each task. Accepted shapes are resources × tasks, resources × tasks × dimensions, one value per task, and tasks × dimensions. The last two apply to every resource. |
| `capacities` | one value per resource, or resources × dimensions array | Non-negative capacity of each resource. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `ResourceAssignmentSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `assignment` | `dict` | Resource of each task. |
| `loads` | `dict[resource, list[float]]` | Capacity used on each resource, by dimension. |

```python
from qpiai_opt.opt_templates import CapacitatedResourceAssignment

problem = CapacitatedResourceAssignment(
    tasks=["etl", "train", "report"],
    resources=["node-1", "node-2"],
    costs=[[4, 9, 3], [5, 6, 4]],
    requirements=[[2, 4], [6, 16], [1, 2]],  # CPU and memory of each task
    capacities=[[4, 8], [8, 16]],
)
solution = problem.solve(client=client)

print(solution.assignment)  # {'etl': 'node-1', 'train': 'node-2', 'report': 'node-1'}
print(solution.loads)  # {'node-1': [3.0, 6.0], 'node-2': [6.0, 16.0]}
print(solution.objective)  # 13.0
```

### Class: `ComputeWorkloadConsolidation`

```text
ComputeWorkloadConsolidation(
    workloads,
    hosts,
    *,
    affinity=None,
    anti_affinity=None,
    spread=None,
    max_migrations=None,
)
```

Place virtual machines, containers, or jobs on hosts at minimum power and migration cost.

| Parameter | Type | Contract |
| --- | --- | --- |
| `workloads` | mapping | Workload to its demand or to a mapping of workload fields. |
| `hosts` | mapping | Host to its capacity or to a mapping of host fields. At least one host is required. |
| `affinity` | iterable of workload groups or `None` | Each group must run on one host. |
| `anti_affinity` | iterable of workload groups or `None` | The members of each group must run on different hosts. |
| `spread` | iterable of workload groups or `None` | The members of each group must run in different fault domains. |
| `max_migrations` | `int` or `None` | Largest number of workloads that may leave their current host. |

Workload fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `demand` | 0 | Non-negative amount, or a mapping from resource to amount. |
| `host` | none | Current host. |
| `migration_cost` | 0 | Non-negative cost of moving the workload away from its current host. |
| `hosts` | all | Hosts on which the workload may run. |

Host fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `capacity` | unlimited | Amount, or a mapping from resource to amount. Resources not listed are unlimited. |
| `active_cost` | 0 | Cost of keeping the host powered on, such as idle power. |
| `unit_costs` | 0 | Non-negative cost per unit of resource used, as one value or a mapping from resource to cost. |
| `max_utilization` | 1 | Usable fraction of the capacity, from 0 to 1. |
| `domain` | the host itself | Fault domain, such as a rack or an availability zone. |
| `always_on` | `False` | `True` keeps the host powered on without workloads. |

Demands and capacities must either all be numbers or all be mappings. A workload that fits on none of its permitted hosts raises `ValueError`.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `ConsolidationSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `placement` | `dict` | Host of each workload. |
| `active` | `list` | Hosts that are powered on. |
| `migrations` | `list` | Workloads moved away from their current host. |
| `utilization` | `dict` | Fraction of the full capacity used on each active host: a mapping from resource to fraction, or one number when demands are numbers. Unlimited resources report 0. |

```python
from qpiai_opt.opt_templates import ComputeWorkloadConsolidation

problem = ComputeWorkloadConsolidation(
    workloads={
        "web": {"demand": {"cpu": 4, "memory": 8}, "host": "h1", "migration_cost": 5},
        "db": {"demand": {"cpu": 6, "memory": 32}, "host": "h2", "migration_cost": 20},
        "cache": {"demand": {"cpu": 2, "memory": 16}, "host": "h1", "migration_cost": 5},
    },
    hosts={
        "h1": {"capacity": {"cpu": 16, "memory": 64}, "active_cost": 100},
        "h2": {"capacity": {"cpu": 16, "memory": 64}, "active_cost": 100},
    },
)
solution = problem.solve(client=client)

print(solution.placement)  # {'web': 'h2', 'db': 'h2', 'cache': 'h2'}
print(solution.active)  # ['h2']
print(solution.migrations)  # ['web', 'cache']
print(solution.objective)  # 110.0
```

#### Method: `evaluate`

```text
evaluate(placement, powered=(), result=None)
```

`placement` gives the position of the host in `hosts` for each workload in input order, or -1 for a workload without a host. `powered` lists the positions of additional hosts that are powered on without workloads.

### Class: `DependencyConfigurationOptimization`

```text
DependencyConfigurationOptimization(
    packages,
    *,
    depends=None,
    conflicts=None,
    install=None,
    remove=None,
    installed=None,
    criteria=None,
)
```

Select package versions, or product features and options, that satisfy all dependencies, conflicts, and requests at minimum weighted cost. At most one version of each package is selected.

| Parameter | Type | Contract |
| --- | --- | --- |
| `packages` | mapping | Package to its versions, oldest first, as a list or as a mapping from version to its non-negative cost. |
| `depends` | iterable or `None` | Rules `(spec, alternatives)`: if `spec` is selected, at least one alternative must be. `alternatives` is one spec or a list of specs. |
| `conflicts` | iterable or `None` | Pairs of specs that cannot be selected together. |
| `install` | iterable or `None` | Specs that must be selected. |
| `remove` | iterable or `None` | Specs that must not be selected. |
| `installed` | mapping or `None` | Package to its current version. |
| `criteria` | mapping or `None` | Non-negative weights of the criteria in the table below. |

A spec is a package name, which means any version, a pair `(package, version)`, or a pair `(package, [versions])`. Unknown packages and versions raise `ValueError` in `install` and `installed`. In `depends`, `conflicts`, and `remove` they match nothing, so a dependency on an unknown package cannot be satisfied.

| Criterion | Default weight | Counted for |
| --- | --- | --- |
| `removed` | 1 | Each installed package that is not selected |
| `changed` | 1 | Each installed package selected in another version |
| `new` | 0 | Each selected package that was not installed |
| `outdated` | 0 | Each selected package that is not at its latest version |

Version costs are added with weight 1.

Formulations: `MILP` (default), `HUBO`, `QUBO`, `ISING`.

Returns `DependencySolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `configuration` | `dict` | Selected version of each selected package. |
| `removed` | `list` | Installed packages that are not selected. |
| `changed` | `list` | Installed packages selected in another version. |
| `new` | `list` | Selected packages that were not installed. |

```python
from qpiai_opt.opt_templates import DependencyConfigurationOptimization

problem = DependencyConfigurationOptimization(
    {"app": [1, 2], "lib": [1, 2, 3], "ssl": [1, 2]},
    depends=[(("app", 2), [("lib", [2, 3])]), ("lib", ["ssl"])],
    conflicts=[(("lib", 3), ("ssl", 1))],
    install=[("app", 2)],
    installed={"app": 1, "lib": 1, "ssl": 1},
)
solution = problem.solve(client=client)

print(solution.configuration)  # {'app': 2, 'lib': 2, 'ssl': 1}
print(solution.changed)  # ['app', 'lib']
print(solution.objective)  # 2.0
```

#### Method: `evaluate`

```text
evaluate(configuration, result=None, duplicates=0)
```

`configuration` maps each selected package to its version. Unknown entries raise `KeyError`. A nonzero `duplicates` adds a violation stating that this number of packages has several versions selected.

### Class: `RegisterAllocation`

```text
RegisterAllocation(
    registers,
    *,
    live_ranges=None,
    interference=None,
    spill_costs=None,
    moves=None,
    allowed=None,
    precolored=None,
)
```

Assign program variables to processor registers so that variables live at the same time never share one. Variables without a register are spilled to memory. The objective is the total spill cost plus the weight of the register moves that remain.

| Parameter | Type | Contract |
| --- | --- | --- |
| `registers` | `int` or iterable of distinct names | Number of registers, numbered from 0, or their names. |
| `live_ranges` | mapping or `None` | Variable to one interval `(start, end)` or a list of intervals. The end is exclusive. Variables with overlapping intervals interfere. |
| `interference` | iterable of pairs or `None` | Additional pairs of variables that may not share a register. |
| `spill_costs` | mapping or `None` | Variable to its non-negative spill cost. `inf` requires a register. Missing entries are 1. |
| `moves` | iterable or `None` | Copies `(a, b)` or `(a, b, weight)`. The non-negative weight, 1 by default, is saved when both variables share a register. |
| `allowed` | mapping or `None` | Variable to the registers it may use. |
| `precolored` | mapping or `None` | Variable to its required register. |

The variables are all names that appear in the arguments other than `registers`.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `AllocationSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `registers` | `dict` | Register of each variable that has one. |
| `spilled` | `list` | Variables kept in memory. |
| `coalesced` | `list[tuple]` | Moves whose two variables share a register. |

```python
from qpiai_opt.opt_templates import RegisterAllocation

problem = RegisterAllocation(
    2,
    live_ranges={"a": (0, 4), "b": (1, 5), "c": (2, 3), "d": (5, 8)},
    spill_costs={"a": 10, "b": 8, "c": 2, "d": 6},
    moves=[("b", "d")],
    precolored={"a": 0},
)
solution = problem.solve(client=client)

print(solution.registers)  # {'a': 0, 'b': 1, 'd': 1}
print(solution.spilled)  # ['c']
print(solution.coalesced)  # [('b', 'd')]
print(solution.objective)  # 2.0
```

#### Method: `evaluate`

```text
evaluate(registers, result=None, violations=())
```

`registers` maps variables to registers, and variables left out are spilled. Unknown names raise `KeyError`. `violations` supplies messages to place before those the method finds.

## Communications and networks

### Class: `ErrorCorrectionDecoding`

```text
ErrorCorrectionDecoding(
    parity_check,
    *,
    llr=None,
    received=None,
    error_rate=None,
    noise_variance=None,
    syndrome=None,
)
```

Find the most likely codeword of a binary linear code, or the most likely error pattern for a syndrome.

```latex
$$
\min_{x\in\{0,1\}^n}\ \sum_i L_i x_i,\qquad Hx\equiv s\pmod 2,\qquad L_i=\ln\frac{P(x_i=0)}{P(x_i=1)}
$$
```

Decoding a codeword uses $s=0$. The arguments select the source of the log-likelihood ratios $L_i$:

| Arguments | Decodes | Log-likelihood ratios |
| --- | --- | --- |
| `llr` | Codeword | The values supplied |
| `received`, `error_rate` | Codeword | Received bits 0 or 1 from a binary symmetric channel |
| `received`, `noise_variance` | Codeword | Received real values from an additive white Gaussian noise channel, with bit 0 sent as $+1$ and bit 1 as $-1$ |
| `syndrome`, `error_rate` | Error pattern | Error probability of each bit |
| `syndrome`, `llr` | Error pattern | The values supplied |
| `syndrome` | Error pattern | All equal, which finds the pattern with the fewest errors |

Other combinations raise `ValueError`.

| Parameter | Type | Contract |
| --- | --- | --- |
| `parity_check` | checks × bits array or SciPy sparse matrix | Parity-check matrix $H$ with entries 0 and 1. |
| `llr` | one value per bit | `inf` fixes the bit to 0 and `-inf` fixes it to 1. |
| `received` | one value per bit | Channel output. |
| `error_rate` | number or one value per bit | Probability from 0 to 1. |
| `noise_variance` | `float` | Positive noise variance. |
| `syndrome` | one bit per check | Parities $s$. |

If no bit pattern satisfies the parity checks together with the fixed bits, the constructor raises `ValueError`.

Formulations: `MILP` (default), `HUBO`, `QUBO`, `ISING`.

Returns `DecodingSolution`, whose `objective` is the sum of $L_i$ over the bits equal to 1, leaving out infinite values:

| Field | Type | Meaning |
| --- | --- | --- |
| `bits` | `list[int]` | Codeword or error pattern. |
| `unsatisfied` | `list[int]` | Indices of the parity checks that fail. |

```python
from qpiai_opt.opt_templates import ErrorCorrectionDecoding

hamming = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
problem = ErrorCorrectionDecoding(hamming, received=[1, 1, 1, 0, 1, 0, 0], error_rate=0.05)
solution = problem.solve(client=client)

print(solution.bits)  # [1, 1, 1, 0, 0, 0, 0]
print(solution.unsatisfied)  # []
```

### Class: `MIMODetection`

```text
MIMODetection(channel, received, modulation='QPSK', *, scale=None)
```

Detect the symbols sent over a multiple-input multiple-output (MIMO) channel by maximum likelihood.

```latex
$$
\min_{s\in\mathcal{S}^{n}}\ \lVert y-Hs\rVert_2^2
$$
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `channel` | receive × transmit array | Finite real or complex channel matrix $H$. A one-dimensional array describes one transmit stream. |
| `received` | one value per receive antenna | Finite real or complex vector $y$. |
| `modulation` | `str` or `int` | `"BPSK"`, `"QPSK"`, `"16QAM"`, `"64QAM"`, `"256QAM"`, or `"1024QAM"`, with case and hyphens ignored, or the order of a square QAM constellation with a power-of-two side. Order 2 is BPSK. |
| `scale` | `float` or `None` | Positive factor $a$ of the constellation points $a(\pm1,\pm3,\dots)$ on each axis. `None` gives the constellation unit average energy. |

Formulations: `MILP` (default), `ISING`, `QUBO`, `HUBO`.

Returns `DetectionSolution`, whose `objective` is the squared residual:

| Field | Type | Meaning |
| --- | --- | --- |
| `symbols` | `list[complex]` | Detected symbol of each transmit stream. |
| `bits` | `list[tuple[int, ...]]` | Gray-coded bits of each symbol: in-phase bits, then quadrature bits, most significant first. |

```python
from qpiai_opt.opt_templates import MIMODetection

channel = [[1 + 0.5j, 0.2 - 0.1j], [0.3 + 0.2j, 0.9 - 0.4j]]
received = [0.6 - 0.3j, -0.4 + 1.1j]
problem = MIMODetection(channel, received, modulation="QPSK")
solution = problem.solve(client=client)

print(solution.bits)  # [(1, 0), (0, 1)]
print(round(solution.objective, 6))  # 0.400446
```

### Class: `NetworkMonitorPlacement`

```text
NetworkMonitorPlacement(
    graph,
    *,
    flows=None,
    volumes=None,
    costs=None,
    candidates=None,
    budget=None,
)
```

Place monitors on network nodes to observe all traffic at minimum cost, or as much traffic as a budget allows. A monitor observes every link at its node. With `flows`, it observes every flow whose path passes through its node.

| Parameter | Type | Contract |
| --- | --- | --- |
| `graph` | [graph](api-templates.md#graph-inputs) | Edge weights are the traffic volumes of the links, unless `volumes` is given. |
| `flows` | mapping or sequence of node paths, or `None` | Flows to observe in place of links. Mapping keys become the flow labels, and positions are used otherwise. |
| `volumes` | one value per link or flow, mapping from flow to value, or `None` | Non-negative volumes. A flow without a value has volume 1. |
| `costs` | mapping or `None` | Node to its non-negative monitor cost. Missing entries are 1. |
| `candidates` | iterable of nodes or `None` | Nodes that may host a monitor. `None` allows all. |
| `budget` | `float` or `None` | Non-negative limit on the total monitor cost. |

Without `budget`, every link or flow must be observed and the monitor cost is minimized. A link or flow that no candidate can observe raises `ValueError`. With `budget`, the observed volume is maximized.

Formulations: `MILP` (default), `HUBO`, `QUBO`, `ISING`. The HUBO formulation accepts at most 20 candidates per flow.

Returns `MonitorSolution`, whose `objective` is the monitor cost, or the observed volume with `budget`:

| Field | Type | Meaning |
| --- | --- | --- |
| `monitors` | `list` | Nodes that host a monitor. |
| `unmonitored` | `list` | Links or flows that are not observed. |
| `monitored_volume` | `float` | Observed volume. |

```python
from qpiai_opt.opt_templates import NetworkMonitorPlacement

problem = NetworkMonitorPlacement(
    [("r1", "r2"), ("r2", "r3"), ("r3", "r4"), ("r2", "r4")], costs={"r1": 1, "r2": 2, "r3": 2, "r4": 1}
)
solution = problem.solve(client=client)

print(solution.monitors)  # ['r2', 'r4']
print(solution.monitored_volume)  # 4.0
print(solution.objective)  # 3.0
```

### Class: `WirelessSpatialReuse`

```text
WirelessSpatialReuse(
    weights,
    *,
    conflicts=None,
    gains=None,
    noise=None,
    sinr_threshold=None,
    powers=1.0,
    power_control=False,
    channels=1,
)
```

Choose the links that transmit at the same time, and their channels, to maximize the total weight of the active links.

| Parameter | Type | Contract |
| --- | --- | --- |
| `weights` | one value per link | Weight of the link, such as its rate or queue length. |
| `conflicts` | iterable of index pairs or `None` | Links that cannot use the same channel. |
| `gains` | links × links array or `None` | Non-negative channel gain $G_{kl}$ from the transmitter of link $k$ to the receiver of link $l$. Enables the interference model below. |
| `noise` | `float` | Non-negative noise power $N$. Required with `gains`. |
| `sinr_threshold` | `float` | Non-negative threshold $\gamma$. Required with `gains`. |
| `powers` | number or one value per link | Non-negative transmit power $P_l$. |
| `power_control` | `bool` | `True` lets the solver choose each power from 0 to `powers`. Requires a positive `noise` when the threshold is positive. |
| `channels` | `int` | Number of orthogonal channels, at least 1. A link uses at most one. |

With `gains`, every active link must reach the signal-to-interference-plus-noise ratio $\gamma$ on its channel:

```latex
$$
\frac{G_{ll}P_l}{N+\sum_{k\ne l}G_{kl}P_k}\ge\gamma
$$
```

`conflicts` and `gains` may be combined.

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`. The QUBO, HUBO, and ISING formulations do not accept `gains`.

Returns `SpatialReuseSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `active` | `dict[int, int]` | Channel of each active link. |
| `powers` | `dict[int, float]` | Transmit power of each active link. Empty without `gains`. |
| `sinr` | `dict[int, float]` | Ratio reached by each active link. Empty without `gains`. |

```python
from qpiai_opt.opt_templates import WirelessSpatialReuse

problem = WirelessSpatialReuse(
    [4, 5, 3, 2],
    gains=[[100, 30, 5, 0], [30, 100, 30, 5], [5, 30, 100, 30], [0, 5, 30, 100]],
    noise=1,
    sinr_threshold=5,
)
solution = problem.solve(client=client)

print(solution.active)  # {0: 0, 2: 0}
print({link: round(float(value), 3) for link, value in solution.sinr.items()})  # {0: 16.667, 2: 16.667}
print(solution.objective)  # 7.0
```

## Sensing and tracking

### Class: `GeometricCorrespondenceSelection`

```text
GeometricCorrespondenceSelection(
    source,
    target,
    noise_bound,
    *,
    correspondences=None,
    scale=1.0,
    one_to_one=True,
)
```

Select the highest-weight set of pairwise-consistent point matches and fit a proper rotation and translation. Two matches $(p_a,q_a)$ and $(p_b,q_b)$ are consistent if

```latex
$$
\bigl|\,\lVert q_a-q_b\rVert-\sigma\lVert p_a-p_b\rVert\,\bigr|\le 2\beta(1+\sigma)
$$
```

where $\sigma$ is `scale` and $\beta$ is `noise_bound`.

Pairwise distances alone also allow reflections. The template checks exact congruence and orientation when `noise_bound=0`. With positive noise, it checks every fitted match against the pointwise bound $\beta(1+\sigma)$. A failed check is reported in `violations`, or raises `NumericalStabilityError` if a native MILP reported a proven optimum. The optimality guarantee applies to pairwise selection.

| Parameter | Type | Contract |
| --- | --- | --- |
| `source`, `target` | points × 2 or points × 3 array | Point coordinates, in the same dimension. |
| `noise_bound` | `float` | Non-negative bound on the distance of each measured point from its true position. |
| `correspondences` | iterable or `None` | Candidate matches `(i, j)` or `(i, j, weight)` between source point `i` and target point `j`, with non-negative weights, 1 by default. `None` pairs the points in order and requires equal numbers of points. |
| `scale` | `float` | Positive scale factor of the transform. |
| `one_to_one` | `bool` | `True` uses each source point and each target point at most once. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `CorrespondenceSolution`, whose `objective` is the total weight of the selected matches:

| Field | Type | Meaning |
| --- | --- | --- |
| `inliers` | `list[tuple[int, int]]` | Selected matches `(i, j)`. |
| `rotation` | `numpy.ndarray` or `None` | Rotation matrix $R$. |
| `translation` | `numpy.ndarray` or `None` | Translation $t$, so that $q\approx\sigma Rp+t$. |
| `rmse` | `float` or `None` | Root-mean-square distance between the transformed source points and their targets. |

The last three fields are `None` with fewer than two selected matches.

```python
from qpiai_opt.opt_templates import GeometricCorrespondenceSelection

source = [[0, 0], [1, 0], [0, 1], [2, 2]]
target = [[5, 5], [5, 6], [4, 5], [9, 9]]  # the first three points rotate by 90 degrees
problem = GeometricCorrespondenceSelection(source, target, noise_bound=0.01)
solution = problem.solve(client=client)

print(solution.inliers)  # [(0, 0), (1, 1), (2, 2)]
print(solution.rotation.round(6).tolist())  # [[0.0, -1.0], [1.0, 0.0]]
print(solution.translation.round(6).tolist())  # [5.0, 5.0]
```

#### Method: `fit`

```text
fit(source_indices, target_indices)
```

Return `(rotation, translation, rmse)` of the least-squares rigid transform, at the scale of the problem, that maps the listed source points onto the listed target points. The two lists must be non-empty and of equal length.

### Class: `MeasurementAssociation`

```text
MeasurementAssociation(hypotheses, sizes, *, unassigned_costs=0.0)
```

Associate measurements across lists, such as tracks with detections or the detections of several sensors, at minimum total cost. Each measurement belongs to at most one selected hypothesis.

| Parameter | Type | Contract |
| --- | --- | --- |
| `hypotheses` | iterable of `(members, cost)` | `members` has one entry per list, a measurement index or `None`. `cost` is typically a negative log-likelihood ratio and may be negative. If the same members appear twice, the lower cost is used. |
| `sizes` | iterable of `int` | Number of measurements in each list. |
| `unassigned_costs` | number, or one entry per list | Cost of a measurement in no selected hypothesis. Each entry is a number or one value per measurement. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `AssociationSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `associations` | `list[tuple]` | Members of each selected hypothesis. |
| `unassigned` | `dict[int, list[int]]` | Unassigned measurements of each list. |

```python
from qpiai_opt.opt_templates import MeasurementAssociation

problem = MeasurementAssociation.from_costs(
    [[1.0, 4.0, float("inf")], [3.0, 1.5, 6.0]], miss_costs=5.0, false_alarm_costs=2.0
)
solution = problem.solve(client=client)

print(solution.associations)  # [(0, 0), (1, 1)]
print(solution.unassigned)  # {0: [], 1: [2]}
print(solution.objective)  # 4.5
```

#### Method: `from_costs`

```text
MeasurementAssociation.from_costs(costs, *, miss_costs=0.0, false_alarm_costs=0.0)
```

Class method for tracks and measurements. `costs` is a tracks × measurements array in which `inf` excludes the pair. `miss_costs` is the cost of a track without a measurement and `false_alarm_costs` the cost of a measurement without a track, each a number or one value per track or measurement.

#### Method: `from_tracks`

```text
MeasurementAssociation.from_tracks(
    predictions,
    covariances,
    measurements,
    *,
    detection_probability=0.9,
    clutter_density=1e-3,
    gate_probability=0.99,
)
```

Class method that computes the costs from the predicted measurements $\hat z_t$ of the tracks and their innovation covariances $S_t$:

```latex
$$
c_{tm}=-\ln\frac{P_D\,\mathcal{N}(z_m;\hat z_t,S_t)}{\lambda},\qquad c_t^{\mathrm{miss}}=-\ln(1-P_D)
$$
```

A measurement without a track costs 0.

| Parameter | Type | Contract |
| --- | --- | --- |
| `predictions` | tracks × dimensions array | Predicted measurements $\hat z_t$. |
| `covariances` | tracks × dimensions × dimensions array | Symmetric positive-definite matrices $S_t$. |
| `measurements` | measurements × dimensions array | Measurements $z_m$. |
| `detection_probability` | `float` | $P_D$, strictly between 0 and 1. |
| `clutter_density` | `float` | Positive density $\lambda$ of false alarms per unit of measurement volume. |
| `gate_probability` | `float` | Probability in $(0,1]$ that a true measurement falls inside the chi-square gate. Pairs outside the gate are excluded. 1 disables gating. |

#### Method: `evaluate`

```text
evaluate(associations, result=None)
```

`associations` lists the members of the hypotheses to select. A tuple that is not a hypothesis of the problem is reported as a violation.

### Class: `SensorCoverageOptimization`

```text
SensorCoverageOptimization(
    detection,
    *,
    costs=None,
    weights=None,
    budget=None,
    max_sensors=None,
    required_probability=None,
)
```

Choose sensor sites to maximize the expected detected weight within a limit, or to reach a required detection probability at minimum cost. Sensors detect independently, so a chosen set $A$ detects target $j$ with probability

```latex
$$
P_j=1-\prod_{i\in A}(1-p_{ij})
$$
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `detection` | sites × targets array, or mapping | Detection probability $p_{ij}$ from 0 to 1. A mapping has the form `{site: {target: probability}}`, and missing pairs are 0. |
| `costs` | mapping, one value per site, or `None` | Non-negative sensor cost. Missing entries are 1. |
| `weights` | mapping, one value per target, or `None` | Non-negative target weight. Missing entries are 1. |
| `budget` | `float` or `None` | Non-negative limit on the total cost. |
| `max_sensors` | `int` or `None` | Largest number of sensors. |
| `required_probability` | `float` or `None` | Probability in $(0,1]$ that every target must reach. |

Give `budget`, `max_sensors`, or both to maximize the detected weight. Give `required_probability` alone to minimize the cost. If all sensors together cannot reach the required probability, the constructor raises `ValueError`.

Formulations: `MILP` (default), `HUBO`, `QUBO`, `ISING`. The HUBO formulation accepts at most 20 sites per target. When some probabilities lie strictly between 0 and 1, `required_probability` is available only in the MILP formulation.

Returns `SensorCoverageSolution`, whose `objective` is the expected detected weight, or the cost with `required_probability`:

| Field | Type | Meaning |
| --- | --- | --- |
| `sensors` | `list` | Chosen sites. |
| `detection` | `dict` | Detection probability of each target. |

```python
from qpiai_opt.opt_templates import SensorCoverageOptimization

problem = SensorCoverageOptimization(
    {"s1": {"gate": 0.9, "yard": 0.4}, "s2": {"yard": 0.8}, "s3": {"gate": 0.5, "dock": 0.7}},
    max_sensors=2,
)
solution = problem.solve(client=client)

print(solution.sensors)  # ['s1', 's3']
print({target: round(p, 6) for target, p in solution.detection.items()})  # {'gate': 0.95, 'yard': 0.4, 'dock': 0.7}
print(round(solution.objective, 6))  # 2.05
```

#### Method: `evaluate`

```text
evaluate(sensors, result=None)
```

`sensors` lists the chosen sites. An unknown site raises `ValueError`.

## Materials and life sciences

### Class: `MaterialsConfigurationOptimization`

```text
MaterialsConfigurationOptimization(
    sites,
    species,
    interactions,
    *,
    basis='occupation',
    composition=None,
    chemical_potentials=None,
    fixed=None,
)
```

Find the arrangement of species on lattice sites that has the lowest energy in a cluster expansion.

| Parameter | Type | Contract |
| --- | --- | --- |
| `sites` | `int` or iterable of distinct labels | Number of sites, labelled from 0, or their labels. |
| `species` | iterable of distinct labels | At least two species. Represent a vacancy as a species. |
| `interactions` | iterable | Energy terms in the form set by `basis`. |
| `basis` | `str` | `"occupation"` or `"spin"`, as described below. |
| `composition` | mapping or `None` | Species to its exact number of sites. The numbers must add up to the number of sites. `None` leaves the composition free. |
| `chemical_potentials` | mapping or `None` | Species to $\mu_s$. Subtracts $\mu_sN_s$ from the energy, where $N_s$ is the number of sites occupied by the species. |
| `fixed` | mapping or `None` | Site to its required species. |

| `basis` | Interaction | Contribution to the energy |
| --- | --- | --- |
| `"occupation"` | `(sites, species, energy)` | `energy` when each listed site holds the species at the same position of the second tuple |
| `"spin"` | `(sites, energy)` | `energy` multiplied by $\prod_i\sigma_i$ over the listed sites, where $\sigma_i=+1$ for the first species and $-1$ for the second. Requires exactly two species. |

An empty `sites` tuple adds a constant.

Formulations: `MILP` (default), `HUBO`, `ISING`, `QUBO`.

Returns `MaterialsConfigurationSolution`:

| Field | Type | Meaning |
| --- | --- | --- |
| `configuration` | `dict` | Species on each site. |
| `composition` | `dict[species, int]` | Number of sites of each species. |

The `objective` is `nan` if a decoded sample leaves a site without exactly one species.

```python
from qpiai_opt.opt_templates import MaterialsConfigurationOptimization

ring = [((i, (i + 1) % 4), 1.0) for i in range(4)]
problem = MaterialsConfigurationOptimization(
    4, ["A", "B"], ring, basis="spin", composition={"A": 2, "B": 2}, fixed={0: "A"}
)
solution = problem.solve(client=client)

print(solution.configuration)  # {0: 'A', 1: 'B', 2: 'A', 3: 'B'}
print(solution.composition)  # {'A': 2, 'B': 2}
print(solution.objective)  # -4.0
```

### Class: `ProteinDesignOptimization`

```text
ProteinDesignOptimization(rotamers, self_energies=None, pair_energies=None, *, triple_energies=None)
```

Choose one rotamer at each position of a protein to minimize the total energy. An optimal solution is the global minimum-energy conformation for the energies supplied.

```latex
$$
\min_r\ \sum_iE_i(r_i)+\sum_{i<j}E_{ij}(r_i,r_j)+\sum_{i<j<k}E_{ijk}(r_i,r_j,r_k)
$$
```

| Parameter | Type | Contract |
| --- | --- | --- |
| `rotamers` | mapping | Position to its candidate rotamer labels, at least one. Labels may identify the amino acid and its conformation, such as `("LEU", 3)`. |
| `self_energies` | mapping or `None` | Position to one energy per rotamer. |
| `pair_energies` | mapping or `None` | Pair of positions `(i, j)` to an array of energies, with the rotamers of `i` as rows and those of `j` as columns. |
| `triple_energies` | mapping or `None` | Triple of positions to a three-dimensional array of energies, with one axis per position in the order of the key. |

Missing energies are 0. Terms for positions absent from `rotamers` are ignored.

Formulations: `MILP` (default), `QUBO`, `HUBO`, `ISING`.

Returns `RotamerSolution`, whose `rotamers: dict` maps each position to the chosen rotamer. The `objective` is `nan` if a decoded sample leaves a position without exactly one rotamer.

```python
from qpiai_opt.opt_templates import ProteinDesignOptimization

problem = ProteinDesignOptimization(
    {10: ["ALA", "LEU"], 14: ["SER", "VAL"]},
    self_energies={10: [0.0, -1.0], 14: [-0.5, -0.8]},
    pair_energies={(10, 14): [[0.0, -0.2], [0.1, 1.5]]},
)
solution = problem.solve(client=client)

print(solution.rotamers)  # {10: 'LEU', 14: 'SER'}
print(round(solution.objective, 6))  # -1.4
```

## Selection of configurations

### Class: `DisjointConfigurationSelection`

```text
DisjointConfigurationSelection(configurations, values=None)
```

Select configurations of maximum total value that share no component, such as a machine, a channel, or a slot.

| Parameter | Type | Contract |
| --- | --- | --- |
| `configurations` | mapping or sequence | Components used by each configuration. Mapping keys become the labels, and positions are used otherwise. |
| `values` | mapping, one value per configuration, or `None` | Value of each configuration. A mapping needs an entry for every configuration. `None` gives each value 1. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `ConfigurationSolution`, whose `configurations: list` holds the labels of the selected configurations.

```python
from qpiai_opt.opt_templates import DisjointConfigurationSelection

problem = DisjointConfigurationSelection(
    {"A": ["press", "robot"], "B": ["robot", "oven"], "C": ["oven", "packer"]},
    values={"A": 5, "B": 8, "C": 4},
)
solution = problem.solve(client=client)

print(solution.configurations)  # ['A', 'C']
print(solution.objective)  # 9.0
```

### Class: `PatternSelectionOptimization`

```text
PatternSelectionOptimization(patterns, costs=None, *, requirements=None)
```

Select patterns of minimum total cost that serve every requirement exactly once. Crew pairings that cover flights and production campaigns that cover orders have this structure.

| Parameter | Type | Contract |
| --- | --- | --- |
| `patterns` | mapping or sequence | Requirements served by each pattern. Mapping keys become the labels, and positions are used otherwise. |
| `costs` | mapping, one value per pattern, or `None` | Cost of each pattern. A mapping needs an entry for every pattern. `None` gives each cost 1. |
| `requirements` | iterable or `None` | Requirements to serve exactly once, each in at least one pattern. Other requirements may be served any number of times. `None` includes all. |

Formulations: `MILP` (default), `QUBO`, `ISING`, `HUBO`.

Returns `PatternSelectionSolution`, whose `patterns: list` holds the labels of the selected patterns.

```python
from qpiai_opt.opt_templates import PatternSelectionOptimization

problem = PatternSelectionOptimization(
    {"P1": ["f1", "f2"], "P2": ["f3"], "P3": ["f2", "f3"], "P4": ["f1"]},
    costs={"P1": 8, "P2": 5, "P3": 6, "P4": 4},
)
solution = problem.solve(client=client)

print(solution.patterns)  # ['P3', 'P4']
print(solution.objective)  # 10.0
```
