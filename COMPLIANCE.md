# Standards Compliance

This document describes the fire protection engineering standards that this software implements and how compliance is achieved in the codebase.

## NFPA 291 — Fire Flow Testing and Marking of Hydrants

### N^1.85 Supply Curve Extrapolation

Water supply curves are generated using the standard N^1.85 method:

    Qd = Qr * [(Ps - Pd) / (Ps - Pr)]^(1/1.85)

Implementation: `fire_flow_test.py` — `calc_available_flow()`

### Freeman / Underwriters Pitot Flow Formula

Hydrant discharge from pitot readings uses the standard formula:

    Q = 29.83 * c * d^2 * sqrt(p)

Discharge coefficients per NFPA 291: smooth (0.90), square (0.80), projecting (0.70), flow tube (0.95).

Implementation: `fire_flow_test.py` — `calc_pitot_flow()`

### Hydrant Classification

Flow at 20 psi residual is classified per NFPA 291 thresholds and bonnet colors:

| Class | Flow (GPM) | Color |
|-------|------------|-------|
| AA    | >= 1,500   | Light Blue |
| A     | 1,000–1,499| Green |
| B     | 500–999    | Orange |
| C     | < 500      | Red |

Implementation: `fire_flow_test.py` — `classify_hydrant()`

### Flow Rounding

Flows are rounded per NFPA 291 convention: nearest 100 GPM above 1,000 GPM, nearest 50 GPM below.

Implementation: `fire_flow_test.py` — `round_flow()`

### Pressure Drop Adequacy

Warnings are issued when the test pressure drop is below 25% of static (NFPA 291 recommendation) or below 10 psi (AWWA minimum).

Implementation: `fire_flow_test.py` — `analyze_flow_test()`

## NFPA 13 — Standard for the Installation of Sprinkler Systems

### Hazen-Williams Friction Loss

Pipe friction is calculated using the Hazen-Williams equation prescribed by NFPA 13:

    pf = (4.52 * Q^1.85) / (C^1.85 * d^4.87)    [psi per foot]

Implementation: `fire_flow_test.py` — `calc_hw_friction_loss()`

### Hazen-Williams C-Factors

Pipe material C-factors match NFPA 13 Table 27.2.3.2.1:

| Material | C-Factor |
|----------|----------|
| PVC / CPVC | 150 |
| Copper Tubing | 150 |
| HDPE | 150 |
| Stainless Steel | 150 |
| Fiberglass (FRP) | 150 |
| Cement-Lined Ductile Iron | 120 |
| New Steel (Schedule 40, wet) | 120 |
| Steel (dry/preaction) | 100 |
| Steel (wet, 10+ years) | 100 |
| Unlined Cast Iron | 100 |

Implementation: `data/materials.py` — `PIPE_MATERIALS`

### Fitting Equivalent Lengths

Fittings are modeled as equivalent pipe lengths with base values at C=120 (Schedule 40 steel). For other materials, lengths are adjusted per NFPA 13 Table 27.2.3.3.1:

    L_eq_adjusted = L_eq_base * (120 / C_material)^1.85

Implementation: `data/fittings.py` — `get_equivalent_length()`

### Minimum Sprinkler Operating Pressure

The 7 psi minimum end-head pressure required by NFPA 13 is enforced as the default in sprinkler flow calculations (Q = K * sqrt(P)).

Implementation: `data/hazards.py` — `calculate_minimum_flow()`

### Occupancy Hazard Classifications

Design densities, areas, and hose stream allowances follow NFPA 13 Figure 11.2.3.1.1 and Table 11.2.3.1.2:

| Hazard | Density (gpm/sqft) | Area (sqft) | Hose Stream (GPM) |
|--------|-------------------|-------------|-------------------|
| Light Hazard | 0.10 | 1,500 | 100 |
| Ordinary Hazard Group 1 | 0.15 | 1,500 | 250 |
| Ordinary Hazard Group 2 | 0.20 | 1,500 | 250 |
| Extra Hazard Group 1 | 0.30 | 2,500 | 500 |
| Extra Hazard Group 2 | 0.40 | 2,500 | 500 |

Implementation: `data/hazards.py` — `NFPA13_HAZARD_CLASSES`

### Sprinkler K-Factors

Standard K-factor values are provided for common sprinkler types (K-4.9 through K-25.2) per NFPA 13 listings.

Implementation: `data/hazards.py` — `SPRINKLER_K_FACTORS`

### Three-Point Demand Curve (D1/D2/D3)

System demand is modeled as three points per standard practice:

- **D1** (0 GPM): Elevation head only — static starting pressure
- **D2** (sprinkler flow): Elevation + pipe friction + fittings + devices + sprinkler pressure
- **D3** (total flow): D2 pressure held constant, with hose stream flow added horizontally

D3 is horizontal because hose streams enter at the base of riser (via FDC) and do not add friction through building piping.

Implementation: `fire_flow_test.py` — `calculate_system_demand()`

### Elevation Pressure

Elevation head is calculated at 0.433 psi per foot (1 psi = 2.31 ft of water).

### Device Losses

Devices are modeled via either fixed pressure loss or the Cv method:

    Loss = (Q / Cv)^2

Implementation: `fire_flow_test.py` — `calc_device_loss()`

## Graphing

Supply curves are plotted on an N^1.85 scale (flow axis raised to the 1.85 power), which renders the Hazen-Williams supply curve as a straight line. This matches standard fire protection N^1.85 graph paper used in industry practice.

Implementation: `fire_flow_gui.py` — custom matplotlib scale
