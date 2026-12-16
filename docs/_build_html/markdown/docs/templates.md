# Problem templates

`qpiai_opt.opt_templates` contains 57 classes for common optimization problems. Each class takes the data of its problem, builds the model, solves it, and returns the answer in the terms of the problem: a route, a schedule, or a set of selected items instead of a vector of variables. Use the [modeller](modelling-workflows.md) for problems that no template covers.

## Solve a problem

Three vehicles of capacity 10 deliver goods from node 0 to four customers:

```python
import os

from qpiai_opt.opt_solvers import Client
from qpiai_opt.opt_templates import VehicleRouting

client = Client(api_key=os.environ["QPIAI_OPT_API_KEY"])

problem = VehicleRouting(
    distances=[
        [0, 4, 6, 8, 7],
        [4, 0, 3, 9, 10],
        [6, 3, 0, 5, 9],
        [8, 9, 5, 0, 4],
        [7, 10, 9, 4, 0],
    ],
    demands=[0, 5, 5, 6, 4],
    capacities=[10, 10, 10],
)
solution = problem.solve(client=client)

if solution.feasible:
    print(solution.objective)  # 32.0
    print(solution.routes)  # [[4, 3], [1, 2], []]
```

The constructor validates the data and raises `ValueError` or `TypeError` with the argument at fault. `solve()` runs on the local solver unless another mode is selected.

## Read the solution

Every solution has the same four members, and each template adds its own fields, such as `routes` above.

| Member | Meaning |
| --- | --- |
| `objective` | Value of the problem's objective, such as distance, cost, or revenue. Constraint penalties are not included. |
| `feasible` | `True` when the solution meets every requirement of the problem. |
| `violations` | One message for each unmet requirement. |
| `result` | Solver result from which the solution was decoded. |

Check `feasible` before using a solution from a QUBO, HUBO, or Ising formulation. These formulations express constraints as penalties, so a heuristic solver can return a sample that breaks one. An infeasible LP or MILP has no solution to decode, and `solve()` raises `RuntimeError`.

`solution.result.info()` states whether optimality was proven:

```python
info = solution.result.info()
print(info.optimality_proven)  # True
print(info.guarantee)  # "global_optimum"
```

The [common solve information](local-solving.md#common-solve-information) table defines these fields.

## Choose a formulation

`problem.formulations` lists the formulations of a template, default first. Select another by name:

```python
print(problem.formulations)  # ("MILP", "QUBO", "ISING", "HUBO")
solution = problem.solve(formulation="QUBO", client=client, seed=7)
```

The QUBO, HUBO, and Ising solvers are heuristic unless their result reports a proven optimum.

| Formulation | Use it for |
| --- | --- |
| `LP`, `MILP` | Proven optima and bounds. One of these is the default of every template except `MaxCut`. |
| `QUBO`, `ISING` | Annealing and gate-based algorithms. |
| `HUBO` | Annealing on the higher-order polynomial, without auxiliary variables where the template has a native HUBO form. |

All formulations of an instance have the same optimal objective value, except that the MILP formulations of `MinimumCostFlow` and `MulticommodityFlow` restrict flows to integers. Binary formulations usually need more variables than the MILP, since slack variables encode the inequalities. `problem.to_model("QUBO").summary()` shows the size before a solve. Some templates restrict a formulation to certain inputs, such as integer weights. The class section in the API reference states each restriction, and the constructor or `to_model()` raises `ValueError` when it applies.

`penalty` sets the weight of the constraint penalties. The default weight keeps every optimum feasible. A smaller weight can make the search easier for a heuristic solver, but the optimum of the penalized model may then be infeasible, which `violations` reports.

## Add constraints

`to_model()` returns an ordinary [`Model`](api-modeller.md#class-model). Change it, solve it, and pass the result to `interpret()`:

```python
from qpiai_opt.opt_solvers import solve
from qpiai_opt.opt_templates import Knapsack

problem = Knapsack(values=[60, 100, 120], weights=[10, 20, 30], capacity=50)
model = problem.to_model()
print(model.summary())  # shows the variable names and constraints

item = {variable.name: variable for variable in model.variables()}
model.add_constraint(item["x[0]"] + item["x[1]"] <= 1, label="one_of_the_first_two")

solution = problem.interpret(solve(model, client=client))
print(solution.quantities)  # [0, 1, 1]
```

`interpret()` checks the requirements of the template. It does not check constraints added to the model, which the solver enforces and [`model.constraint_violations()`](api-modeller.md#method-constraint_violations) evaluates.

## Run on QpiAI Platform

`mode="platform"` submits the model as a job, which can consume credits:

```python
solution = problem.solve(mode="platform", client=client)
print(solution.result.job_id)
```

Options of the platform solver are passed by keyword, for example `hardware="gpu"`, `time_limit=600` for a MILP, or `max_evaluations=30000` for a QUBO. The [template defaults](api-templates.md#method-solve) apply to the settings left out. See [routing modes](local-solving.md#modes) for `"auto"` and the [platform client](platform-client.md) for jobs and credits.

## Run a gate-based algorithm

Pass `algorithm` to solve the QUBO or Ising formulation with a [gate-based algorithm](quantum-optimization.md):

```python
import os

from qpiai_opt.opt_templates import MaxCut
from qpiai_opt.quantum import QAOA, QpiAIQuantumAuth, QuantumRun

QpiAIQuantumAuth.login(api_key=os.environ["QPIAI_QCLOUD_API_KEY"])

problem = MaxCut([(0, 1), (1, 2), (2, 3), (3, 0)])
solution = problem.solve(algorithm=QAOA(reps=2), execution=QuantumRun(shots=1024, seed=7))
print(solution.partition)
```

This requires the `quantum` extra. Each binary variable takes one qubit, so check the number of variables with `problem.to_model("QUBO").summary()` first. If no sample satisfies the constraints, `solve()` raises `RuntimeError`.

## Catalogue

### Combinatorial and network problems

| Area | Template | Purpose |
| --- | --- | --- |
| Assignment | [`LinearAssignment`](api-templates.md#class-linearassignment) | Assign rows to columns at minimum total cost, using each row and each column at most once. |
|  | [`GeneralizedAssignment`](api-templates.md#class-generalizedassignment) | Assign every task to exactly one agent at minimum cost, within the capacity of each agent. |
|  | [`QuadraticAssignment`](api-templates.md#class-quadraticassignment) | Place facilities at distinct locations at minimum total flow multiplied by distance. |
| Graph partitioning and colouring | [`MaxCut`](api-templates.md#class-maxcut) | Divide the nodes of a weighted graph into two sides so that the edges between them have maximum total weight. |
|  | [`GraphPartitioning`](api-templates.md#class-graphpartitioning) | Divide the nodes of a graph into balanced parts so that the edges between different parts have minimum total weight. |
|  | [`NumberPartitioning`](api-templates.md#class-numberpartitioning) | Divide numbers into groups whose sums are as equal as possible. |
|  | [`GraphColoring`](api-templates.md#class-graphcoloring) | Colour the nodes of a graph so that adjacent nodes have different colours. |
| Knapsack and bin packing | [`Knapsack`](api-templates.md#class-knapsack) | Select items of maximum total value within capacity. |
|  | [`MultipleKnapsack`](api-templates.md#class-multipleknapsack) | Pack each item into at most one of several knapsacks so that the packed items have maximum total value. |
|  | [`BinPacking`](api-templates.md#class-binpacking) | Pack every item into bins at minimum total bin cost. |
| Set selection | [`SetCover`](api-templates.md#class-setcover) | Choose subsets of minimum total cost that together contain every element. |
|  | [`SetPacking`](api-templates.md#class-setpacking) | Choose pairwise disjoint subsets of maximum total weight. |
|  | [`SetPartitioning`](api-templates.md#class-setpartitioning) | Choose subsets of minimum total cost that contain every element exactly once. |
|  | [`MaximumCoverage`](api-templates.md#class-maximumcoverage) | Choose subsets within a budget so that the elements they contain have maximum total weight. |
| Vertex selection | [`MaximumIndependentSet`](api-templates.md#class-maximumindependentset) | Select nodes of maximum total weight, no two of them adjacent. |
|  | [`MaximumClique`](api-templates.md#class-maximumclique) | Select nodes of maximum total weight, every two of them adjacent. |
|  | [`MinimumVertexCover`](api-templates.md#class-minimumvertexcover) | Select nodes of minimum total weight so that every edge has at least one selected endpoint. |
| Matching and satisfiability | [`Matching`](api-templates.md#class-matching) | Select edges of maximum total weight that share no node. |
|  | [`HypergraphMatching`](api-templates.md#class-hypergraphmatching) | Select hyperedges of maximum total weight that share no vertex. |
|  | [`MaxSAT`](api-templates.md#class-maxsat) | Satisfy every hard clause while the unsatisfied soft clauses have minimum total weight. |
| Scheduling | [`JobShop`](api-templates.md#class-jobshop) | Schedule jobs on machines to minimize the makespan, which is the time at which the last operation ends. |
| Routing | [`TravelingSalesman`](api-templates.md#class-travelingsalesman) | Find the shortest tour or path that visits every node, or one node of every cluster. |
|  | [`VehicleRouting`](api-templates.md#class-vehiclerouting) | Serve every customer exactly once with vehicles that start and end at their depots, at minimum travel and vehicle cost. |
| Network flow and design | [`MinimumCostFlow`](api-templates.md#class-minimumcostflow) | Send flow from supply nodes to demand nodes through a directed network at minimum cost. |
|  | [`MulticommodityFlow`](api-templates.md#class-multicommodityflow) | Route several commodities through one directed network at minimum cost. |
|  | [`MinimumSpanningTree`](api-templates.md#class-minimumspanningtree) | Select edges of minimum total weight that connect all nodes without a cycle. |
|  | [`SteinerTree`](api-templates.md#class-steinertree) | Select edges of minimum total weight that connect the terminals. |
|  | [`RectilinearSteinerTree`](api-templates.md#class-rectilinearsteinertree) | Connect points in the plane with horizontal and vertical segments of minimum total length. |
|  | [`NetworkDesign`](api-templates.md#class-networkdesign) | Choose the edges to build so that all demands can be routed and all connectivity requirements hold, at minimum construction and routing cost. |

### Industrial problems

| Area | Template | Purpose |
| --- | --- | --- |
| Logistics and supply chain | [`CargoAcceptanceOptimization`](api-templates-industrial.md#class-cargoacceptanceoptimization) | Accept cargo bookings and allocate them to compartments to maximize revenue. |
|  | [`FleetDistributionOptimization`](api-templates-industrial.md#class-fleetdistributionoptimization) | Deliver orders from depots with a fleet of mixed vehicle types at minimum cost. |
|  | [`SupplyChainNetworkDesign`](api-templates-industrial.md#class-supplychainnetworkdesign) | Choose facilities and shipments that serve customer demand through a multi-stage network at minimum cost. |
| Manufacturing and production | [`CuttingStockOptimization`](api-templates-industrial.md#class-cuttingstockoptimization) | Cut pieces from bars, rolls, or boards of stock length to meet demand at minimum stock cost. |
|  | [`FacilityLayoutOptimization`](api-templates-industrial.md#class-facilitylayoutoptimization) | Place machines or departments at distinct candidate locations to minimize material-handling, placement, and relocation cost. |
|  | [`MachiningToolPathOptimization`](api-templates-industrial.md#class-machiningtoolpathoptimization) | Order the points that a machine visits to minimize cycle time, which is the sum of travel and tool-change time. |
|  | [`ManufacturingOperationSequencing`](api-templates-industrial.md#class-manufacturingoperationsequencing) | Assign operations to machines and sequence them subject to precedence relations. |
|  | [`MaterialBlendingOptimization`](api-templates-industrial.md#class-materialblendingoptimization) | Blend ingredients into products that meet their specifications at minimum cost, net of product revenue. |
|  | [`ProductionLotSizing`](api-templates-industrial.md#class-productionlotsizing) | Plan production quantities and setups for several items over a horizon of periods. |
| Energy | [`UnitCommitmentOptimization`](api-templates-industrial.md#class-unitcommitmentoptimization) | Decide which generating units run in each period and how much they produce, at minimum operating cost. |
| Electronic design automation | [`InterconnectTopologyOptimization`](api-templates-industrial.md#class-interconnecttopologyoptimization) | Route nets through a routing graph at minimum wire, via, and overflow cost. |
|  | [`LithographyMaskDecomposition`](api-templates-industrial.md#class-lithographymaskdecomposition) | Assign layout features to exposure masks for multiple patterning, so that few features on the same mask are closer than the minimum spacing and few features are split between masks. |
|  | [`NetlistPartitioning`](api-templates-industrial.md#class-netlistpartitioning) | Divide the cells of a netlist into parts within resource limits so that few nets connect different parts. |
| Computing and software | [`CapacitatedResourceAssignment`](api-templates-industrial.md#class-capacitatedresourceassignment) | Assign every task to one resource at minimum cost within the capacity of each resource. |
|  | [`ComputeWorkloadConsolidation`](api-templates-industrial.md#class-computeworkloadconsolidation) | Place virtual machines, containers, or jobs on hosts at minimum power and migration cost. |
|  | [`DependencyConfigurationOptimization`](api-templates-industrial.md#class-dependencyconfigurationoptimization) | Select package versions, or product features and options, that satisfy all dependencies, conflicts, and requests at minimum weighted cost. |
|  | [`RegisterAllocation`](api-templates-industrial.md#class-registerallocation) | Assign program variables to processor registers so that variables live at the same time never share one. |
| Communications and networks | [`ErrorCorrectionDecoding`](api-templates-industrial.md#class-errorcorrectiondecoding) | Find the most likely codeword of a binary linear code, or the most likely error pattern for a syndrome. |
|  | [`MIMODetection`](api-templates-industrial.md#class-mimodetection) | Detect the symbols sent over a multiple-input multiple-output (MIMO) channel by maximum likelihood. |
|  | [`NetworkMonitorPlacement`](api-templates-industrial.md#class-networkmonitorplacement) | Place monitors on network nodes to observe all traffic at minimum cost, or as much traffic as a budget allows. |
|  | [`WirelessSpatialReuse`](api-templates-industrial.md#class-wirelessspatialreuse) | Choose the links that transmit at the same time, and their channels, to maximize the total weight of the active links. |
| Sensing and tracking | [`GeometricCorrespondenceSelection`](api-templates-industrial.md#class-geometriccorrespondenceselection) | Select the largest set of mutually consistent point matches between two point sets, and fit the rigid transform that aligns them. |
|  | [`MeasurementAssociation`](api-templates-industrial.md#class-measurementassociation) | Associate measurements across lists, such as tracks with detections or the detections of several sensors, at minimum total cost. |
|  | [`SensorCoverageOptimization`](api-templates-industrial.md#class-sensorcoverageoptimization) | Choose sensor sites to maximize the expected detected weight within a limit, or to reach a required detection probability at minimum cost. |
| Materials and life sciences | [`MaterialsConfigurationOptimization`](api-templates-industrial.md#class-materialsconfigurationoptimization) | Find the arrangement of species on lattice sites that has the lowest energy in a cluster expansion. |
|  | [`ProteinDesignOptimization`](api-templates-industrial.md#class-proteindesignoptimization) | Choose one rotamer at each position of a protein to minimize the total energy. |
| Selection of configurations | [`DisjointConfigurationSelection`](api-templates-industrial.md#class-disjointconfigurationselection) | Select configurations of maximum total value that share no component, such as a machine, a channel, or a slot. |
|  | [`PatternSelectionOptimization`](api-templates-industrial.md#class-patternselectionoptimization) | Select patterns of minimum total cost that serve every requirement exactly once. |
