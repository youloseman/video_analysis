"""Road aero test: CdA per lap from a rider's own FIT file, and whether a change is real.

Out-and-back laps on one road, power + speed. Every lap is put on one road
coordinate and cut to the same stretch of asphalt both ways, so the start and
the turnaround (braking) are out. Per lap the energy balance gives CdA and a
constant along-road wind (Chung 2012, "Estimating CdA with a power meter";
ported from the Aero_sim R&D scripts ``lap_pairs_cda.py`` / ``chung.py``,
checked on road tests of 2025-06-28, 2026-11-12 and 2026-12-15).

The number a rider acts on is the DIFFERENCE between two setups, with an
error from the spread of repeated laps. The absolute CdA rests on assumed
Crr and mass and is shown as such.

The FIT file is parsed in memory and never stored: it holds a GPS track,
often from the rider's home.
"""

from .analysis import RoadTestError, analyse, candidate_laps
from .fit import Ride, parse_fit

__all__ = ["Ride", "RoadTestError", "analyse", "candidate_laps", "parse_fit"]
