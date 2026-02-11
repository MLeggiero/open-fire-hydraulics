# Fire Hydrant Flow Test Analyzer

N^1.85 water supply analysis tool based on the Hazen-Williams formula and NFPA 291
standards. Takes fire hydrant flow test data, computes available fire flow at
various residual pressures, classifies the hydrant, and renders the supply curve
on industry-standard N^1.85 graph paper.

Designed as the foundation for a more comprehensive fire data suite.

---

## Quick Start

### GUI (recommended)

```
pip install matplotlib
python fire_flow_gui.py
```

### CLI

```
python fire_flow_test.py                           # interactive mode
python fire_flow_test.py --json test.json          # load from JSON
python fire_flow_test.py --csv tests.csv           # batch from CSV
```

---

## Requirements

- Python 3.11+
- matplotlib (GUI only, `pip install matplotlib`)
- tkinter (included with standard Python on Windows/macOS)

---

## Features

### Core Analysis (fire_flow_test.py)

- **N^1.85 extrapolation** from a single hydrant flow test to compute available
  flow at any residual pressure target
- **Dual input modes**: enter flow rate directly (GPM) or compute it from pitot
  pressure using the Freeman/Underwriters formula
- **NFPA 291 classification**: Class AA / A / B / C with bonnet color assignment
  based on available flow at 20 psi
- **System K-factor** calculation for quick flow estimation
- **Supply curve generation**: 50-point (flow, pressure) curve from static down
  to 0 psi residual
- **3-point demand curve analysis**:
  - *D1 (0 GPM)*: Elevation head loss only (static starting point)
  - *D2 (sprinkler flow)*: All losses at sprinkler demand + sprinkler pressure
  - *D3 (total flow)*: All losses at sprinkler + hose flow (pass/fail point)
- **Multi-segment piping**: model systems with different pipe sizes, materials,
  and components along the flow path (e.g., underground service + building riser)
- **Standard fittings library**: 90° elbows, tees, valves, check valves with
  equivalent lengths by pipe size, auto-adjusted for material C-factor
- **Export**: JSON results with full metadata, CSV supply curve points

### GUI (fire_flow_gui.py)

- **Interactive N^1.85 graph** with matplotlib embedded in a tkinter window.
  The x-axis uses a custom power scale (Q^1.85) so the supply curve plots as a
  straight line, matching industry-standard N^1.85 graph paper.
- **Configurable axis range**: click "Axis Settings" in the toolbar to set
  custom x/y limits, or reset to auto-fit.
- **Dynamic tick labels**: tick positions adapt to the current zoom level so
  labels never overlap. The 0 GPM mark is always visible when in range.
- **AHJ residual pressure**: set the minimum allowable residual pressure
  required by the Authority Having Jurisdiction (default 20 psi). The graph
  draws a reference line and marks the intersection point where the supply
  curve crosses this threshold.
- **System demand analysis** with 3-point demand curve:
  - *Simple mode*: single pipe segment with length, diameter, material, fittings
  - *Multi-segment mode*: multiple pipe segments for complex piping configurations
  - Select fittings from standard library with auto-calculated equivalent lengths
  - Add devices (backflow preventers, meters) with fixed psi or Cv-based losses
  - Demand curve (green) overlays supply curve (blue) with pass/fail indication
- **Live pitot preview**: when using the pitot method, computed flow updates in
  real time as you enter pitot pressure and outlet parameters.
- **Save / Load**: preserves all inputs (test data, site conditions, residual
  target) as a single JSON file. Also loads CLI-exported JSON and raw
  FlowTestInput JSON.
- **Keyboard shortcuts**: Ctrl+O (load), Ctrl+S (save), Enter (calculate).

---

## CLI Reference

```
usage: fire_flow_test.py [-h] [--json FILE | --csv FILE]
                         [--adjust] [--site-json FILE]
                         [--export-curve FILE] [--export-json FILE]

options:
  --json FILE          Load test data from JSON
  --csv FILE           Load test data from CSV (one row per test)
  --adjust             Enable site adjustment (interactive prompts)
  --site-json FILE     Load site conditions from JSON (implies --adjust)
  --export-curve FILE  Export supply curve to CSV
  --export-json FILE   Export full results to JSON
```

If no input file is given, the program runs in interactive mode and prompts for
all values.

---

## Input Formats

### JSON (test data)

```json
{
  "static_pressure_psi": 65.0,
  "residual_pressure_psi": 42.0,
  "flow_gpm": 1500.0,
  "location": "123 Main St",
  "hydrant_id": "HYD-042",
  "test_date": "2024-06-15"
}
```

`flow_gpm` can be replaced with pitot fields:

```json
{
  "static_pressure_psi": 65.0,
  "residual_pressure_psi": 42.0,
  "pitot_pressure_psi": 28.0,
  "outlet_coefficient": 0.90,
  "outlet_diameter_in": 2.5,
  "num_outlets_flowing": 1
}
```

### JSON (site conditions)

```json
{
  "pipe_length_ft": 200.0,
  "pipe_diameter_in": 6.0,
  "elevation_diff_ft": 15.0,
  "pipe_c_factor": 120.0,
  "fittings": [
    {"description": "90-degree elbow", "equivalent_length_ft": 12.0}
  ],
  "devices": [
    {"description": "Backflow preventer", "fixed_loss_psi": 12.0},
    {"description": "Meter", "cv": 450.0}
  ]
}
```

### CSV (batch tests)

```csv
static_pressure_psi,residual_pressure_psi,flow_gpm,location,hydrant_id
65.0,42.0,1500.0,123 Main St,HYD-042
80.0,55.0,1200.0,456 Oak Ave,HYD-108
```

---

## Output Formats

### JSON export (--export-json)

Contains the full input, computed results (K-factor, available flows,
classification), supply curve points, and metadata including generation
timestamp.

### CSV export (--export-curve)

Two columns: `flow_gpm` and `pressure_psi`, one row per curve point.

### GUI JSON save (Ctrl+S)

Saves everything needed to reload the session:

```json
{
  "flow_test_input": { ... },
  "adjustment_mode": "calc",
  "site_conditions": { ... },
  "residual_target_psi": 20.0
}
```

When using manual loss mode:

```json
{
  "flow_test_input": { ... },
  "adjustment_mode": "manual",
  "manual_loss_psi": 15.0,
  "residual_target_psi": 20.0
}
```

---

## Key Formulas

| Formula | Equation |
|---------|----------|
| **Hazen-Williams friction** | pf = (4.52 * Q^1.85) / (C^1.85 * d^4.87) psi/ft |
| **N^1.85 extrapolation** | Qd = Qr * [(Ps - Pd) / (Ps - Pr)]^0.54 |
| **System K-factor** | K = Qr / (Ps - Pr)^0.54 |
| **Freeman pitot flow** | Q = 29.83 * c * d^2 * sqrt(p) |
| **Elevation loss** | 0.433 psi per foot of elevation |
| **Cv device loss** | loss = (Q / Cv)^2 |

Where:
- Q = flow (GPM), Ps = static pressure, Pr = residual pressure
- Pd = desired residual, Qr = measured flow, Qd = available flow
- C = Hazen-Williams C-factor, d = pipe inside diameter (inches)
- c = outlet discharge coefficient, p = pitot pressure (psi)

---

## Constants & Reference Data

### Outlet Coefficients (NFPA 291)

| Type | Coefficient |
|------|-------------|
| Smooth (rounded) | 0.90 |
| Square (sharp) | 0.80 |
| Projecting (inward) | 0.70 |
| Flow tube | 0.95 |

### Hazen-Williams C-Factors

| Material | C |
|----------|---|
| PVC / Copper | 150 |
| Cement-lined ductile iron | 140 |
| Steel (wet system) | 120 |
| Unlined cast iron / Concrete | 100 |
| Corrugated | 60 |

### NFPA 291 Hydrant Classification

| Class | Flow @ 20 psi | Bonnet Color |
|-------|---------------|--------------|
| AA | >= 1,500 GPM | Light Blue |
| A | 1,000 - 1,499 GPM | Green |
| B | 500 - 999 GPM | Orange |
| C | < 500 GPM | Red |

---

## Project Structure

```
fire_flow_test.py   - Analysis engine, CLI interface
fire_flow_gui.py    - Tkinter + matplotlib GUI
README.md           - This file
data/               - Reference data packages
  __init__.py       - Package initialization
  materials.py      - Pipe materials with C-factors
  fittings.py       - Standard fittings with equivalent lengths
  hazards.py        - NFPA 13 hazard classifications
```

`fire_flow_gui.py` imports from `fire_flow_test.py` -- both files must be in
the same directory.

---

## Multi-Segment Piping Support

The system supports modeling piping runs with multiple segments of different
sizes, materials, and components. This is common in real-world installations
where the underground service pipe differs from the building riser.

### Example: Underground + Riser Configuration

```python
from fire_flow_test import SystemDemand, PipeSegment, StandardFitting

demand = SystemDemand(
    pipe_segments=[
        PipeSegment(
            name="Underground",
            pipe_length_ft=150,
            pipe_diameter_in=6,
            material="cement_lined_ductile_iron",
            elevation_diff_ft=0,
            fittings=[StandardFitting("gate_valve", quantity=1)],
        ),
        PipeSegment(
            name="Riser",
            pipe_length_ft=40,
            pipe_diameter_in=4,
            material="new_steel",
            elevation_diff_ft=25,
            fittings=[
                StandardFitting("90_elbow", quantity=2),
                StandardFitting("check_valve_swing", quantity=1),
            ],
            devices=[DeviceLoss(description="BFP", fixed_loss_psi=12)],
        ),
    ],
    sprinkler_flow_gpm=350,
    sprinkler_pressure_psi=55,
    hose_stream_gpm=100,
)
```

### Material-Adjusted Fittings

Fitting equivalent lengths are automatically adjusted based on pipe material:

```
L_eq_adjusted = L_eq_base × (120 / C)^1.85
```

For smoother pipes (higher C-factor), fittings contribute proportionally less
friction loss. The base equivalent lengths in the database are for Schedule 40
steel at C=120.

---

## Database Files

Reference data is organized in the `data/` package for easy maintenance:

### materials.py

Contains pipe material properties including:
- Human-readable name
- Hazen-Williams C-factor
- Material description

Available materials: PVC, copper, HDPE, cement-lined ductile iron, new steel,
aged steel, stainless steel, fiberglass, concrete, corrugated steel.

### fittings.py

Standard fittings with equivalent lengths by pipe diameter:
- 90° elbow (standard and long radius)
- 45° elbow
- Tee (flow through and branch)
- Gate valve, butterfly valve
- Swing check valve, alarm check valve, dry pipe valve
- Reducer, coupling, strainer

### hazards.py

NFPA 13 occupancy classifications:
- Light hazard, Ordinary hazard (Groups 1 & 2), Extra hazard (Groups 1 & 2)
- Storage classifications
- Sprinkler K-factors

---

## References

- NFPA 291: Recommended Practice for Fire Flow Testing and Marking of Hydrants
- NFPA 13: Standard for the Installation of Sprinkler Systems
- Hazen-Williams equation for friction loss in water piping
- Freeman / Underwriters formula for pitot tube flow measurement
