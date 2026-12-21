"""
Simulation Metrics & Time-Series Telemetry Module.

Tracks real measured parking and traffic statistics during simulation runs
(served count, travel/waiting times, queue lengths, occupancy %, road
congestion %) for both the live dashboard and reproducible benchmarking.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class SimulationMetrics:
    """Real measured performance metrics collected during simulation."""

    sim_elapsed_s: float = 0.0
    total_allocated: int = 0
    total_vehicles_served: int = 0
    reroute_count: int = 0

    travel_distances_px: List[float] = field(default_factory=list)
    route_costs: List[float] = field(default_factory=list)
    travel_times_s: List[float] = field(default_factory=list)
    waiting_times_s: List[float] = field(default_factory=list)
    alloc_times_ms: List[float] = field(default_factory=list)

    # Time-series samples recorded at regular intervals for chart plotting
    sample_interval_s: float = 1.0
    _next_sample_t: float = 0.0
    time_series_s: List[float] = field(default_factory=list)
    occupancy_series_pct: List[float] = field(default_factory=list)
    congestion_series_pct: List[float] = field(default_factory=list)
    queue_series: List[int] = field(default_factory=list)

    def record_allocation(
        self, distance_px: float, route_cost: float, alloc_time_ms: float
    ) -> None:
        self.total_allocated += 1
        self.travel_distances_px.append(float(distance_px))
        self.route_costs.append(float(route_cost))
        self.alloc_times_ms.append(float(alloc_time_ms))

    def record_trip_completed(self, travel_time_s: float, waiting_time_s: float) -> None:
        self.travel_times_s.append(float(travel_time_s))
        self.waiting_times_s.append(float(waiting_time_s))

    def record_vehicle_served(self, exit_wait_s: float) -> None:
        self.total_vehicles_served += 1
        self.waiting_times_s.append(float(exit_wait_s))

    def maybe_sample(
        self,
        occupancy_pct: float,
        congestion_pct: float,
        total_queue_len: int,
    ) -> None:
        if self.sim_elapsed_s >= self._next_sample_t:
            self.time_series_s.append(round(self.sim_elapsed_s, 2))
            self.occupancy_series_pct.append(round(occupancy_pct, 2))
            self.congestion_series_pct.append(round(congestion_pct, 2))
            self.queue_series.append(int(total_queue_len))
            self._next_sample_t = self.sim_elapsed_s + self.sample_interval_s

    @property
    def avg_travel_distance_px(self) -> float:
        return (
            sum(self.travel_distances_px) / len(self.travel_distances_px)
            if self.travel_distances_px
            else 0.0
        )

    @property
    def avg_route_cost(self) -> float:
        return sum(self.route_costs) / len(self.route_costs) if self.route_costs else 0.0

    @property
    def avg_travel_time_s(self) -> float:
        return sum(self.travel_times_s) / len(self.travel_times_s) if self.travel_times_s else 0.0

    @property
    def avg_waiting_time_s(self) -> float:
        return sum(self.waiting_times_s) / len(self.waiting_times_s) if self.waiting_times_s else 0.0

    @property
    def avg_congestion_pct(self) -> float:
        return (
            sum(self.congestion_series_pct) / len(self.congestion_series_pct)
            if self.congestion_series_pct
            else 0.0
        )

    @property
    def throughput_per_min(self) -> float:
        if self.sim_elapsed_s <= 1e-3:
            return 0.0
        return (self.total_vehicles_served / self.sim_elapsed_s) * 60.0

    def to_summary_dict(self) -> Dict[str, float]:
        return {
            "sim_elapsed_s": round(self.sim_elapsed_s, 2),
            "total_allocated": self.total_allocated,
            "total_vehicles_served": self.total_vehicles_served,
            "reroute_count": self.reroute_count,
            "avg_travel_distance_px": round(self.avg_travel_distance_px, 2),
            "avg_route_cost": round(self.avg_route_cost, 2),
            "avg_travel_time_s": round(self.avg_travel_time_s, 2),
            "avg_waiting_time_s": round(self.avg_waiting_time_s, 2),
            "avg_congestion_pct": round(self.avg_congestion_pct, 2),
            "throughput_per_min": round(self.throughput_per_min, 2),
        }
