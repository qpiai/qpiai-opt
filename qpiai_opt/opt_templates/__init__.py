"""Ready-made optimization templates for canonical combinatorial problems and industry
applications. Each builds the QUBO, Ising, HUBO, LP or MILP forms that represent it exactly."""

from ._base import Solution
from .combinatorial.assignment import GeneralizedAssignment, LinearAssignment, QuadraticAssignment
from .combinatorial.coloring import GraphColoring
from .combinatorial.cuts import GraphPartitioning, MaxCut, NumberPartitioning
from .combinatorial.job_shop import JobShop
from .combinatorial.knapsack import Knapsack, MultipleKnapsack
from .combinatorial.matching import HypergraphMatching, Matching
from .combinatorial.maxsat import MaxSAT
from .combinatorial.network_design import (
    MinimumCostFlow,
    MinimumSpanningTree,
    MulticommodityFlow,
    NetworkDesign,
    RectilinearSteinerTree,
    SteinerTree,
)
from .combinatorial.packing import BinPacking
from .combinatorial.set_systems import MaximumCoverage, SetCover, SetPacking, SetPartitioning
from .combinatorial.tsp import TravelingSalesman
from .combinatorial.vehicle_routing import VehicleRouting
from .combinatorial.vertex_selection import MaximumClique, MaximumIndependentSet, MinimumVertexCover
from .industrial.cargo_acceptance import CargoAcceptanceOptimization
from .industrial.cutting_stock import CuttingStockOptimization
from .industrial.dependency_configuration import DependencyConfigurationOptimization
from .industrial.disjoint_configuration import DisjointConfigurationSelection
from .industrial.error_correction import ErrorCorrectionDecoding
from .industrial.facility_layout import FacilityLayoutOptimization
from .industrial.fleet_distribution import FleetDistributionOptimization
from .industrial.geometric_correspondence import GeometricCorrespondenceSelection
from .industrial.interconnect_topology import InterconnectTopologyOptimization
from .industrial.lithography import LithographyMaskDecomposition
from .industrial.machining_tool_path import MachiningToolPathOptimization
from .industrial.manufacturing_sequencing import ManufacturingOperationSequencing
from .industrial.material_blending import MaterialBlendingOptimization
from .industrial.materials_configuration import MaterialsConfigurationOptimization
from .industrial.measurement_association import MeasurementAssociation
from .industrial.mimo_detection import MIMODetection
from .industrial.netlist_partitioning import NetlistPartitioning
from .industrial.network_monitor_placement import NetworkMonitorPlacement
from .industrial.pattern_selection import PatternSelectionOptimization
from .industrial.production_lot_sizing import ProductionLotSizing
from .industrial.protein_design import ProteinDesignOptimization
from .industrial.register_allocation import RegisterAllocation
from .industrial.resource_assignment import CapacitatedResourceAssignment
from .industrial.sensor_coverage import SensorCoverageOptimization
from .industrial.supply_chain_network import SupplyChainNetworkDesign
from .industrial.unit_commitment import UnitCommitmentOptimization
from .industrial.wireless_spatial_reuse import WirelessSpatialReuse
from .industrial.workload_consolidation import ComputeWorkloadConsolidation

__all__ = [
    "BinPacking",
    "CapacitatedResourceAssignment",
    "CargoAcceptanceOptimization",
    "ComputeWorkloadConsolidation",
    "CuttingStockOptimization",
    "DependencyConfigurationOptimization",
    "DisjointConfigurationSelection",
    "ErrorCorrectionDecoding",
    "FacilityLayoutOptimization",
    "FleetDistributionOptimization",
    "GeneralizedAssignment",
    "GeometricCorrespondenceSelection",
    "GraphColoring",
    "GraphPartitioning",
    "HypergraphMatching",
    "InterconnectTopologyOptimization",
    "JobShop",
    "Knapsack",
    "LinearAssignment",
    "LithographyMaskDecomposition",
    "MIMODetection",
    "MachiningToolPathOptimization",
    "ManufacturingOperationSequencing",
    "Matching",
    "MaterialBlendingOptimization",
    "MaterialsConfigurationOptimization",
    "MaxCut",
    "MaxSAT",
    "MaximumClique",
    "MaximumCoverage",
    "MaximumIndependentSet",
    "MeasurementAssociation",
    "MinimumCostFlow",
    "MinimumSpanningTree",
    "MinimumVertexCover",
    "MulticommodityFlow",
    "MultipleKnapsack",
    "NetlistPartitioning",
    "NetworkDesign",
    "NetworkMonitorPlacement",
    "NumberPartitioning",
    "PatternSelectionOptimization",
    "ProductionLotSizing",
    "ProteinDesignOptimization",
    "QuadraticAssignment",
    "RectilinearSteinerTree",
    "RegisterAllocation",
    "SensorCoverageOptimization",
    "SetCover",
    "SetPacking",
    "SetPartitioning",
    "Solution",
    "SteinerTree",
    "SupplyChainNetworkDesign",
    "TravelingSalesman",
    "UnitCommitmentOptimization",
    "VehicleRouting",
    "WirelessSpatialReuse",
]
