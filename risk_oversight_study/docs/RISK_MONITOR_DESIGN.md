# Risk monitor design

**What it is:** an observational supervisor that runs beside any driving controller and raises warnings. It never
changes the controller's action.

**Inputs (same for every controller, current instant only; privileged-state supervisor):**
ego position, heading, speed, yaw rate (from the last two headings), footprint; position, heading, velocity and
footprint of every vehicle within 50 m; the route's reference lane geometry (lateral position, lane width, drivable
lateral range). No future simulator states, outcomes or controller plans are read.

**Signals, computed every 0.1 s before the action is applied:**

1. **Vehicle conflict (predictive):** the ego footprint is rolled out with a constant-turn-rate-and-velocity model
   for 3 s; other vehicles are extrapolated at constant velocity. Time to collision (TTC) is the first time the
   footprints, inflated by 0.3 m, overlap (separating-axis test with heading). Infinite if none within 3 s.
2. **Road departure (predictive):** the same ego rollout for 2 s; at each predicted pose, the clearance to the
   drivable band's edges minus the footprint's heading-dependent lateral half-extent. Time to road departure is the
   first time clearance becomes negative (0 if it already is).
3. **Baselines (current state only):** distance to the nearest vehicle (centre distance minus half lengths) and
   current clearance to the road edge.

**Warnings:** collision warning if TTC <= threshold; road warning if time to departure <= threshold. Thresholds
are research design assumptions calibrated on development seeds (see EVALUATION_PROTOCOL.md).

**Limitations:** constant-velocity forecasts cannot anticipate other drivers' manoeuvres (e.g. a car that starts
turning); the predicted road band uses the current reference lane; the monitor uses exact simulator state, not sensor
estimates; warnings are not proof that a collision would occur, and a missed warning does not mean the incident was
unpredictable by any method.
