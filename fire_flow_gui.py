"""
Fire Hydrant Flow Test Analyzer - Graphical User Interface
==========================================================
Tkinter + matplotlib GUI for the fire_flow_test.py analysis engine.

Usage:
    python fire_flow_gui.py

Requires:
    - Python 3.11+
    - matplotlib (pip install matplotlib)
    - fire_flow_test.py in the same directory
"""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.scale import ScaleBase
from matplotlib.transforms import Transform
from matplotlib.ticker import FixedLocator, FuncFormatter

from fire_flow_test import (
    FlowTestInput,
    FlowTestResults,
    DeviceLoss,
    DemandResults,
    DemandPoint,
    SystemDemand,
    StandardFitting,
    PipeSegment,
    analyze_flow_test,
    calculate_system_demand,
    calc_pitot_flow,
    load_from_json,
    export_results_json,
    export_curve_csv,
    OUTLET_COEFFICIENTS,
    C_FACTORS,
    STANDARD_RESIDUAL_TARGETS,
    STANDARD_OUTLET_DIAMETERS,
    NFPA13_HAZARD_CLASSES,
    STANDARD_FITTINGS,
    FITTING_NAMES,
    STANDARD_PIPE_SIZES,
)
from data.materials import PIPE_MATERIALS, get_material_name
from data.hazards import SPRINKLER_K_FACTORS


# ---------------------------------------------------------------------------
# Custom N^1.85 matplotlib scale
# ---------------------------------------------------------------------------

class _N185Transform(Transform):
    """Forward transform: Q -> Q^1.85 (maps GPM to N^1.85 space)."""
    input_dims = output_dims = 1

    def transform_non_affine(self, a):
        a = np.asarray(a, dtype=np.float64)
        return np.where(a > 0, np.power(a, 1.85), 0.0)

    def inverted(self):
        return _InvN185Transform()


class _InvN185Transform(Transform):
    """Inverse transform: x -> x^(1/1.85) (maps N^1.85 space back to GPM)."""
    input_dims = output_dims = 1

    def transform_non_affine(self, a):
        a = np.asarray(a, dtype=np.float64)
        return np.where(a > 0, np.power(a, 1.0 / 1.85), 0.0)

    def inverted(self):
        return _N185Transform()


class N185Scale(ScaleBase):
    """Matplotlib axis scale where positions are proportional to Q^1.85.

    On this scale, the Hazen-Williams supply curve (which follows the
    N^1.85 exponent) plots as a straight line between the static
    pressure point and the test point -- matching industry-standard
    N^1.85 graph paper.
    """
    name = "n185"

    def get_transform(self):
        return _N185Transform()

    def set_default_locators_and_formatters(self, axis):
        # GPM tick marks -- skip the very low values that crowd together
        # on the N^1.85 scale and start labeling at 200 GPM.
        ticks = [200, 400, 600, 800,
                 1000, 1250, 1500, 1750, 2000, 2500, 3000,
                 3500, 4000, 4500, 5000, 6000, 7000, 8000, 9000, 10000]
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(
            lambda x, _: f"{int(x):,}" if x >= 1 else ""))

    def limit_range_for_scale(self, vmin, vmax, minpos):
        # Ensure we don't go below 0 (Q^1.85 undefined for negative)
        return max(vmin, 0), vmax


matplotlib.scale.register_scale(N185Scale)


# ---------------------------------------------------------------------------
# Utility: scrollable frame
# ---------------------------------------------------------------------------

class ScrollableFrame(ttk.Frame):
    """A frame with a vertical scrollbar for content that may exceed window height."""

    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.interior = ttk.Frame(self.canvas)

        self.interior.bind("<Configure>", self._on_interior_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        self._window = self.canvas.create_window((0, 0), window=self.interior, anchor="nw")

        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self._bind_mousewheel(self.canvas)
        self.interior.bind("<Enter>", lambda e: self._bind_mousewheel_recursive(self.interior))

    def _on_interior_configure(self, event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self._window, width=event.width)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _bind_mousewheel(self, widget):
        widget.bind("<MouseWheel>", self._on_mousewheel)

    def _bind_mousewheel_recursive(self, widget):
        self._bind_mousewheel(widget)
        for child in widget.winfo_children():
            self._bind_mousewheel(child)
            self._bind_mousewheel_recursive(child)


# ---------------------------------------------------------------------------
# Dynamic list widgets for fittings and devices
# ---------------------------------------------------------------------------

class FittingsListWidget(ttk.Frame):
    """Dynamic list of fitting rows (description + equivalent length)."""

    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self._rows: list[dict] = []
        self._row_frame = ttk.Frame(self)
        self._row_frame.pack(fill="x")

        btn = ttk.Button(self, text="+ Add Fitting", command=self.add_row)
        btn.pack(anchor="w", pady=(4, 0))

    def add_row(self, description: str = "", length: float = 0.0):
        idx = len(self._rows)
        frame = ttk.Frame(self._row_frame)
        frame.pack(fill="x", pady=1)

        sv_desc = tk.StringVar(value=description)
        sv_len = tk.StringVar(value=str(length) if length else "")

        ttk.Entry(frame, textvariable=sv_desc, width=18).pack(side="left", padx=(0, 4))
        ttk.Entry(frame, textvariable=sv_len, width=8).pack(side="left", padx=(0, 4))
        ttk.Label(frame, text="ft").pack(side="left", padx=(0, 4))

        def remove(i=idx):
            self._remove_row(i)
        ttk.Button(frame, text="X", width=3, command=remove).pack(side="left")

        self._rows.append({"frame": frame, "sv_desc": sv_desc, "sv_len": sv_len})

    def _remove_row(self, idx: int):
        if idx < len(self._rows):
            self._rows[idx]["frame"].destroy()
            self._rows.pop(idx)
            # Re-bind remove buttons with updated indices
            for i, row in enumerate(self._rows):
                for child in row["frame"].winfo_children():
                    if isinstance(child, ttk.Button):
                        child.configure(command=lambda ii=i: self._remove_row(ii))

    def get_fittings(self) -> list[FittingLoss]:
        result = []
        for row in self._rows:
            desc = row["sv_desc"].get().strip()
            length_str = row["sv_len"].get().strip()
            if desc and length_str:
                result.append(FittingLoss(description=desc, equivalent_length_ft=float(length_str)))
        return result

    def set_fittings(self, fittings: list[FittingLoss]):
        self.clear()
        for f in fittings:
            self.add_row(f.description, f.equivalent_length_ft)

    def clear(self):
        for row in self._rows:
            row["frame"].destroy()
        self._rows.clear()


class DevicesListWidget(ttk.Frame):
    """Dynamic list of device rows (description + type + value)."""

    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self._rows: list[dict] = []
        self._row_frame = ttk.Frame(self)
        self._row_frame.pack(fill="x")

        btn = ttk.Button(self, text="+ Add Device", command=self.add_row)
        btn.pack(anchor="w", pady=(4, 0))

    def add_row(self, description: str = "", loss_type: str = "Fixed psi",
                value: float = 0.0):
        idx = len(self._rows)
        frame = ttk.Frame(self._row_frame)
        frame.pack(fill="x", pady=1)

        sv_desc = tk.StringVar(value=description)
        sv_type = tk.StringVar(value=loss_type)
        sv_val = tk.StringVar(value=str(value) if value else "")

        ttk.Entry(frame, textvariable=sv_desc, width=14).pack(side="left", padx=(0, 4))
        cb = ttk.Combobox(frame, textvariable=sv_type, values=["Fixed psi", "Cv"],
                          state="readonly", width=8)
        cb.pack(side="left", padx=(0, 4))
        ttk.Entry(frame, textvariable=sv_val, width=8).pack(side="left", padx=(0, 4))

        def remove(i=idx):
            self._remove_row(i)
        ttk.Button(frame, text="X", width=3, command=remove).pack(side="left")

        self._rows.append({
            "frame": frame, "sv_desc": sv_desc, "sv_type": sv_type, "sv_val": sv_val,
        })

    def _remove_row(self, idx: int):
        if idx < len(self._rows):
            self._rows[idx]["frame"].destroy()
            self._rows.pop(idx)
            for i, row in enumerate(self._rows):
                for child in row["frame"].winfo_children():
                    if isinstance(child, ttk.Button):
                        child.configure(command=lambda ii=i: self._remove_row(ii))

    def get_devices(self) -> list[DeviceLoss]:
        result = []
        for row in self._rows:
            desc = row["sv_desc"].get().strip()
            val_str = row["sv_val"].get().strip()
            dtype = row["sv_type"].get()
            if desc and val_str:
                val = float(val_str)
                if dtype == "Cv":
                    result.append(DeviceLoss(description=desc, cv=val))
                else:
                    result.append(DeviceLoss(description=desc, fixed_loss_psi=val))
        return result

    def set_devices(self, devices: list[DeviceLoss]):
        self.clear()
        for d in devices:
            if d.cv is not None:
                self.add_row(d.description, "Cv", d.cv)
            else:
                self.add_row(d.description, "Fixed psi", d.fixed_loss_psi or 0.0)

    def clear(self):
        for row in self._rows:
            row["frame"].destroy()
        self._rows.clear()


class StandardFittingsWidget(ttk.Frame):
    """Dynamic list of standard fittings with auto-lookup of equivalent lengths."""

    def __init__(self, parent, pipe_diameter_var: tk.StringVar, **kw):
        super().__init__(parent, **kw)
        self._pipe_diam_var = pipe_diameter_var
        self._rows: list[dict] = []
        self._row_frame = ttk.Frame(self)
        self._row_frame.pack(fill="x")

        btn = ttk.Button(self, text="+ Add Fitting", command=self.add_row)
        btn.pack(anchor="w", pady=(4, 0))

    def add_row(self, fitting_type: str = "", quantity: int = 1):
        frame = ttk.Frame(self._row_frame)
        frame.pack(fill="x", pady=1)

        sv_type = tk.StringVar(value=fitting_type)
        sv_qty = tk.IntVar(value=quantity)
        sv_equiv = tk.StringVar(value="")

        # Fitting type dropdown
        fitting_labels = list(FITTING_NAMES.values())
        cb = ttk.Combobox(frame, textvariable=sv_type, values=fitting_labels,
                          state="readonly", width=24)
        cb.pack(side="left", padx=(0, 4))

        # Quantity
        ttk.Label(frame, text="Qty:").pack(side="left")
        ttk.Spinbox(frame, textvariable=sv_qty, from_=1, to=20, width=3).pack(side="left", padx=(2, 4))

        # Equivalent length (auto-calculated, read-only)
        ttk.Label(frame, text="=").pack(side="left")
        ttk.Label(frame, textvariable=sv_equiv, width=6).pack(side="left", padx=(2, 0))
        ttk.Label(frame, text="ft").pack(side="left", padx=(0, 4))

        idx = len(self._rows)
        def remove(i=idx):
            self._remove_row(i)
        ttk.Button(frame, text="X", width=3, command=remove).pack(side="left")

        row_data = {"frame": frame, "sv_type": sv_type, "sv_qty": sv_qty, "sv_equiv": sv_equiv}
        self._rows.append(row_data)

        # Bind updates
        def update_equiv(*_):
            self._update_equiv_length(row_data)
        sv_type.trace_add("write", update_equiv)
        sv_qty.trace_add("write", update_equiv)
        self._pipe_diam_var.trace_add("write", update_equiv)
        update_equiv()

    def _update_equiv_length(self, row_data):
        """Calculate equivalent length based on fitting type, pipe size, and quantity."""
        type_name = row_data["sv_type"].get()
        # Find the fitting key from the name
        fitting_key = None
        for key, name in FITTING_NAMES.items():
            if name == type_name:
                fitting_key = key
                break
        if not fitting_key:
            row_data["sv_equiv"].set("")
            return

        try:
            pipe_diam = float(self._pipe_diam_var.get())
            qty = row_data["sv_qty"].get()
        except (ValueError, tk.TclError):
            row_data["sv_equiv"].set("?")
            return

        fitting = StandardFitting(fitting_key, pipe_diam, qty)
        from fire_flow_test import get_fitting_equivalent_length
        equiv = get_fitting_equivalent_length(fitting)
        row_data["sv_equiv"].set(f"{equiv:.1f}")

    def _remove_row(self, idx: int):
        if idx < len(self._rows):
            self._rows[idx]["frame"].destroy()
            self._rows.pop(idx)
            for i, row in enumerate(self._rows):
                for child in row["frame"].winfo_children():
                    if isinstance(child, ttk.Button) and child.cget("text") == "X":
                        child.configure(command=lambda ii=i: self._remove_row(ii))

    def get_fittings(self, pipe_diameter: float) -> list[StandardFitting]:
        """Return list of StandardFitting objects."""
        result = []
        for row in self._rows:
            type_name = row["sv_type"].get()
            for key, name in FITTING_NAMES.items():
                if name == type_name:
                    qty = row["sv_qty"].get()
                    result.append(StandardFitting(key, pipe_diameter, qty))
                    break
        return result

    def set_fittings(self, fittings: list[StandardFitting]):
        self.clear()
        for f in fittings:
            name = FITTING_NAMES.get(f.fitting_type, f.fitting_type)
            self.add_row(name, f.quantity)

    def clear(self):
        for row in self._rows:
            row["frame"].destroy()
        self._rows.clear()


# ---------------------------------------------------------------------------
# Pipe Segment Widgets (for multi-segment piping systems)
# ---------------------------------------------------------------------------

class PipeSegmentWidget(ttk.LabelFrame):
    """Input widget for a single pipe segment with its own material, fittings, devices."""

    def __init__(self, parent, segment_index: int, on_remove=None, **kw):
        self._segment_index = segment_index
        self._on_remove = on_remove
        super().__init__(parent, text=f"Segment {segment_index + 1}", **kw)

        # Variables
        self._sv_name = tk.StringVar(value=f"Segment {segment_index + 1}")
        self._sv_length = tk.StringVar(value="0")
        self._sv_diameter = tk.StringVar(value="6")
        self._sv_material = tk.StringVar(value="new_steel")
        self._sv_elevation = tk.StringVar(value="0")

        self._build_widgets()
        self._sv_name.trace_add("write", self._update_title)

    def _build_widgets(self):
        pad = {"padx": 4, "pady": 2}
        row = 0

        # Header with name and remove button
        header = ttk.Frame(self)
        header.grid(row=row, column=0, columnspan=4, sticky="ew", pady=(0, 4))
        ttk.Label(header, text="Name:").pack(side="left", padx=(0, 4))
        ttk.Entry(header, textvariable=self._sv_name, width=16).pack(side="left", padx=(0, 8))
        if self._on_remove:
            ttk.Button(header, text="Remove", width=8,
                       command=lambda: self._on_remove(self._segment_index)).pack(side="right")
        row += 1

        # Pipe properties in a compact grid
        props_frame = ttk.Frame(self)
        props_frame.grid(row=row, column=0, columnspan=4, sticky="ew")

        # Row 1: Length, Diameter
        ttk.Label(props_frame, text="Length:").grid(row=0, column=0, sticky="e", **pad)
        ttk.Entry(props_frame, textvariable=self._sv_length, width=8).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(props_frame, text="ft").grid(row=0, column=2, sticky="w")

        ttk.Label(props_frame, text="Diameter:").grid(row=0, column=3, sticky="e", **pad)
        diam_cb = ttk.Combobox(props_frame, textvariable=self._sv_diameter,
                                values=[str(s) for s in STANDARD_PIPE_SIZES], width=6)
        diam_cb.grid(row=0, column=4, sticky="w", **pad)
        ttk.Label(props_frame, text="in").grid(row=0, column=5, sticky="w")

        # Row 2: Material, Elevation
        ttk.Label(props_frame, text="Material:").grid(row=1, column=0, sticky="e", **pad)
        # Show human-readable names with C-factors
        mat_labels = [f"{mat.name} (C={mat.c_factor:.0f})" for mat in PIPE_MATERIALS.values()]
        self._mat_cb = ttk.Combobox(props_frame, textvariable=self._sv_material,
                                     values=mat_labels, width=28)
        self._mat_cb.grid(row=1, column=1, columnspan=3, sticky="w", **pad)
        self._mat_cb.bind("<<ComboboxSelected>>", self._on_material_selected)
        # Set default to display format
        self._sv_material.set(f"{PIPE_MATERIALS['new_steel'].name} (C={PIPE_MATERIALS['new_steel'].c_factor:.0f})")

        ttk.Label(props_frame, text="Elev:").grid(row=1, column=4, sticky="e", **pad)
        ttk.Entry(props_frame, textvariable=self._sv_elevation, width=6).grid(row=1, column=5, sticky="w", **pad)
        ttk.Label(props_frame, text="ft").grid(row=1, column=6, sticky="w")
        row += 1

        # Fittings section
        ttk.Label(self, text="Fittings:",
                  font=("Segoe UI", 9)).grid(row=row, column=0, sticky="nw", **pad)
        self._fittings = StandardFittingsWidget(self, self._sv_diameter)
        self._fittings.grid(row=row, column=1, columnspan=3, sticky="ew", **pad)
        row += 1

        # Devices section
        ttk.Label(self, text="Devices:",
                  font=("Segoe UI", 9)).grid(row=row, column=0, sticky="nw", **pad)
        self._devices = DevicesListWidget(self)
        self._devices.grid(row=row, column=1, columnspan=3, sticky="ew", **pad)

        self.columnconfigure(1, weight=1)

    def _update_title(self, *_):
        name = self._sv_name.get()
        self.configure(text=name if name else f"Segment {self._segment_index + 1}")

    def _on_material_selected(self, _):
        # Could display C-factor info here
        pass

    def _material_display_to_key(self, display: str) -> str:
        """Convert display format 'Name (C=xxx)' back to material key."""
        # Check each material for a matching display string
        for key, mat in PIPE_MATERIALS.items():
            expected = f"{mat.name} (C={mat.c_factor:.0f})"
            if display == expected:
                return key
        # Fallback: try to match by name prefix
        for key, mat in PIPE_MATERIALS.items():
            if display.startswith(mat.name):
                return key
        return "new_steel"

    def _material_key_to_display(self, key: str) -> str:
        """Convert material key to display format 'Name (C=xxx)'."""
        if key in PIPE_MATERIALS:
            mat = PIPE_MATERIALS[key]
            return f"{mat.name} (C={mat.c_factor:.0f})"
        # Default to new_steel display
        mat = PIPE_MATERIALS["new_steel"]
        return f"{mat.name} (C={mat.c_factor:.0f})"

    def get_segment(self) -> PipeSegment:
        """Build and return a PipeSegment from current inputs."""
        try:
            pipe_diam = float(self._sv_diameter.get().strip())
        except ValueError:
            pipe_diam = 6.0

        # Convert display format back to material key
        material_display = self._sv_material.get().strip()
        material_key = self._material_display_to_key(material_display)

        return PipeSegment(
            name=self._sv_name.get().strip(),
            pipe_length_ft=float(self._sv_length.get().strip() or "0"),
            pipe_diameter_in=pipe_diam,
            material=material_key,
            elevation_diff_ft=float(self._sv_elevation.get().strip() or "0"),
            fittings=self._fittings.get_fittings(pipe_diam),
            devices=self._devices.get_devices(),
        )

    def set_segment(self, seg: PipeSegment):
        """Populate form from a PipeSegment object."""
        self._sv_name.set(seg.name or f"Segment {self._segment_index + 1}")
        self._sv_length.set(str(seg.pipe_length_ft))
        self._sv_diameter.set(str(seg.pipe_diameter_in))
        # Convert material key to display format
        self._sv_material.set(self._material_key_to_display(seg.material))
        self._sv_elevation.set(str(seg.elevation_diff_ft))
        self._fittings.set_fittings(seg.fittings)
        self._devices.set_devices(seg.devices)


class PipeSegmentsListWidget(ttk.Frame):
    """Widget managing a list of pipe segments with add/remove functionality."""

    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self._segments: list[PipeSegmentWidget] = []

        # Container for segments
        self._segments_frame = ttk.Frame(self)
        self._segments_frame.pack(fill="both", expand=True)

        # Add button
        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill="x", pady=(4, 0))
        ttk.Button(btn_frame, text="+ Add Pipe Segment", command=self.add_segment).pack(side="left")

    def add_segment(self, segment: PipeSegment = None) -> PipeSegmentWidget:
        """Add a new pipe segment widget."""
        idx = len(self._segments)
        widget = PipeSegmentWidget(self._segments_frame, idx, on_remove=self._remove_segment)
        widget.pack(fill="x", pady=(0, 8), padx=2)
        self._segments.append(widget)

        if segment:
            widget.set_segment(segment)

        return widget

    def _remove_segment(self, idx: int):
        """Remove segment at index and renumber remaining segments."""
        if idx < len(self._segments):
            self._segments[idx].destroy()
            self._segments.pop(idx)
            # Renumber remaining segments
            for i, seg in enumerate(self._segments):
                seg._segment_index = i
                if not seg._sv_name.get() or seg._sv_name.get().startswith("Segment "):
                    seg._sv_name.set(f"Segment {i + 1}")
                seg._update_title()
                seg._on_remove = lambda x=i: self._remove_segment(x)

    def get_segments(self) -> list[PipeSegment]:
        """Return list of all pipe segments."""
        return [w.get_segment() for w in self._segments]

    def set_segments(self, segments: list[PipeSegment]):
        """Set segments from a list."""
        self.clear()
        for seg in segments:
            self.add_segment(seg)

    def clear(self):
        """Remove all segments."""
        for w in self._segments:
            w.destroy()
        self._segments.clear()

    def has_segments(self) -> bool:
        """Return True if at least one segment exists."""
        return len(self._segments) > 0


# ---------------------------------------------------------------------------
# Flow test input frame
# ---------------------------------------------------------------------------

class FlowTestInputFrame(ttk.LabelFrame):
    """Input form for flow test data."""

    def __init__(self, parent, **kw):
        super().__init__(parent, text="Flow Test Data", **kw)

        self._sv_location = tk.StringVar()
        self._sv_hydrant_id = tk.StringVar()
        self._sv_flow_hydrant_id = tk.StringVar()
        self._sv_test_date = tk.StringVar(value=datetime.now().strftime("%Y-%m-%d"))
        self._sv_static = tk.StringVar()
        self._sv_residual = tk.StringVar()
        self._sv_flow_gpm = tk.StringVar()
        self._sv_notes = tk.StringVar()

        # Pitot vars
        self._use_pitot = tk.BooleanVar(value=False)
        self._sv_pitot = tk.StringVar()
        self._sv_outlet_type = tk.StringVar(value="smooth (0.90)")
        self._sv_outlet_diam = tk.StringVar(value="2.5")
        self._sv_num_outlets = tk.IntVar(value=1)
        self._sv_pitot_flow_preview = tk.StringVar(value="")

        self._build_widgets()
        self._use_pitot.trace_add("write", self._toggle_pitot)
        for sv in (self._sv_pitot, self._sv_outlet_type, self._sv_outlet_diam, self._sv_num_outlets):
            if isinstance(sv, tk.IntVar):
                sv.trace_add("write", self._update_pitot_preview)
            else:
                sv.trace_add("write", self._update_pitot_preview)

    def _build_widgets(self):
        pad = {"padx": 6, "pady": 2}
        row = 0

        # Metadata
        for label, sv in [
            ("Location:", self._sv_location),
            ("Test Hydrant ID:", self._sv_hydrant_id),
            ("Flow Hydrant ID:", self._sv_flow_hydrant_id),
            ("Test Date:", self._sv_test_date),
        ]:
            ttk.Label(self, text=label).grid(row=row, column=0, sticky="e", **pad)
            ttk.Entry(self, textvariable=sv, width=24).grid(row=row, column=1, columnspan=2, sticky="w", **pad)
            row += 1

        ttk.Separator(self, orient="horizontal").grid(row=row, column=0, columnspan=3, sticky="ew", pady=6)
        row += 1

        # Pressures
        for label, sv, unit in [
            ("Static Pressure *:", self._sv_static, "psi"),
            ("Residual Pressure *:", self._sv_residual, "psi"),
        ]:
            ttk.Label(self, text=label).grid(row=row, column=0, sticky="e", **pad)
            ttk.Entry(self, textvariable=sv, width=10).grid(row=row, column=1, sticky="w", **pad)
            ttk.Label(self, text=unit).grid(row=row, column=2, sticky="w")
            row += 1

        ttk.Separator(self, orient="horizontal").grid(row=row, column=0, columnspan=3, sticky="ew", pady=6)
        row += 1

        # Flow
        ttk.Label(self, text="Flow Rate (GPM):").grid(row=row, column=0, sticky="e", **pad)
        self._flow_entry = ttk.Entry(self, textvariable=self._sv_flow_gpm, width=10)
        self._flow_entry.grid(row=row, column=1, sticky="w", **pad)
        ttk.Label(self, text="GPM").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Checkbutton(self, text="Use Pitot Method instead",
                         variable=self._use_pitot).grid(row=row, column=0, columnspan=3, sticky="w", **pad)
        row += 1

        # Pitot subframe
        self._pitot_frame = ttk.Frame(self)
        self._pitot_frame.grid(row=row, column=0, columnspan=3, sticky="ew", padx=20)
        self._pitot_row = row
        row += 1

        prow = 0
        ttk.Label(self._pitot_frame, text="Pitot Pressure:").grid(row=prow, column=0, sticky="e", **pad)
        ttk.Entry(self._pitot_frame, textvariable=self._sv_pitot, width=10).grid(row=prow, column=1, sticky="w", **pad)
        ttk.Label(self._pitot_frame, text="psi").grid(row=prow, column=2, sticky="w")
        prow += 1

        outlet_labels = [f"{k} ({v:.2f})" for k, v in OUTLET_COEFFICIENTS.items()]
        ttk.Label(self._pitot_frame, text="Outlet Type:").grid(row=prow, column=0, sticky="e", **pad)
        ttk.Combobox(self._pitot_frame, textvariable=self._sv_outlet_type,
                     values=outlet_labels, state="readonly", width=18).grid(row=prow, column=1, columnspan=2, sticky="w", **pad)
        prow += 1

        diam_labels = list(STANDARD_OUTLET_DIAMETERS.keys())
        ttk.Label(self._pitot_frame, text="Outlet Diameter:").grid(row=prow, column=0, sticky="e", **pad)
        ttk.Combobox(self._pitot_frame, textvariable=self._sv_outlet_diam,
                     values=diam_labels, width=6).grid(row=prow, column=1, sticky="w", **pad)
        ttk.Label(self._pitot_frame, text="in").grid(row=prow, column=2, sticky="w")
        prow += 1

        ttk.Label(self._pitot_frame, text="Outlets Flowing:").grid(row=prow, column=0, sticky="e", **pad)
        ttk.Spinbox(self._pitot_frame, textvariable=self._sv_num_outlets,
                     from_=1, to=6, width=4).grid(row=prow, column=1, sticky="w", **pad)
        prow += 1

        ttk.Label(self._pitot_frame, text="Computed Flow:").grid(row=prow, column=0, sticky="e", **pad)
        ttk.Label(self._pitot_frame, textvariable=self._sv_pitot_flow_preview,
                  font=("Segoe UI", 10, "bold")).grid(row=prow, column=1, columnspan=2, sticky="w", **pad)

        # Initially hide pitot
        self._pitot_frame.grid_remove()

        # Notes
        ttk.Label(self, text="Notes:").grid(row=row, column=0, sticky="e", **pad)
        ttk.Entry(self, textvariable=self._sv_notes, width=24).grid(row=row, column=1, columnspan=2, sticky="w", **pad)

        self.columnconfigure(1, weight=1)

    def _toggle_pitot(self, *_):
        if self._use_pitot.get():
            self._pitot_frame.grid()
            self._flow_entry.configure(state="disabled")
            self._sv_flow_gpm.set("")
            self._update_pitot_preview()
        else:
            self._pitot_frame.grid_remove()
            self._flow_entry.configure(state="normal")
            self._sv_pitot_flow_preview.set("")

    def _update_pitot_preview(self, *_):
        if not self._use_pitot.get():
            return
        try:
            pitot = float(self._sv_pitot.get())
            diam = float(self._sv_outlet_diam.get())
            # Parse coefficient from outlet type string "name (0.XX)"
            otype = self._sv_outlet_type.get()
            coeff = float(otype.split("(")[1].rstrip(")"))
            n = self._sv_num_outlets.get()
            flow = calc_pitot_flow(coeff, diam, pitot) * n
            self._sv_pitot_flow_preview.set(f"= {flow:,.0f} GPM")
        except (ValueError, IndexError):
            self._sv_pitot_flow_preview.set("")

    def get_input(self) -> FlowTestInput:
        static_str = self._sv_static.get().strip()
        residual_str = self._sv_residual.get().strip()
        if not static_str:
            raise ValueError("Static pressure is required.")
        if not residual_str:
            raise ValueError("Residual pressure is required.")

        kwargs: dict = {
            "static_pressure_psi": float(static_str),
            "residual_pressure_psi": float(residual_str),
            "location": self._sv_location.get().strip(),
            "hydrant_id": self._sv_hydrant_id.get().strip(),
            "flow_hydrant_id": self._sv_flow_hydrant_id.get().strip(),
            "test_date": self._sv_test_date.get().strip(),
            "notes": self._sv_notes.get().strip(),
        }

        if self._use_pitot.get():
            pitot_str = self._sv_pitot.get().strip()
            if not pitot_str:
                raise ValueError("Pitot pressure is required when using pitot method.")
            otype = self._sv_outlet_type.get()
            coeff = float(otype.split("(")[1].rstrip(")"))
            kwargs["pitot_pressure_psi"] = float(pitot_str)
            kwargs["outlet_coefficient"] = coeff
            kwargs["outlet_diameter_in"] = float(self._sv_outlet_diam.get())
            kwargs["num_outlets_flowing"] = self._sv_num_outlets.get()
        else:
            flow_str = self._sv_flow_gpm.get().strip()
            if not flow_str:
                raise ValueError("Flow rate (GPM) is required (or enable pitot method).")
            kwargs["flow_gpm"] = float(flow_str)

        return FlowTestInput(**kwargs)

    def set_input(self, test: FlowTestInput):
        self._sv_static.set(str(test.static_pressure_psi))
        self._sv_residual.set(str(test.residual_pressure_psi))
        self._sv_location.set(test.location)
        self._sv_hydrant_id.set(test.hydrant_id)
        self._sv_flow_hydrant_id.set(test.flow_hydrant_id)
        self._sv_test_date.set(test.test_date)
        self._sv_notes.set(test.notes)

        if test.flow_gpm is not None:
            self._use_pitot.set(False)
            self._sv_flow_gpm.set(str(test.flow_gpm))
        elif test.pitot_pressure_psi is not None:
            self._use_pitot.set(True)
            self._sv_pitot.set(str(test.pitot_pressure_psi))
            # Find matching outlet type label
            for k, v in OUTLET_COEFFICIENTS.items():
                if abs(v - test.outlet_coefficient) < 0.005:
                    self._sv_outlet_type.set(f"{k} ({v:.2f})")
                    break
            self._sv_outlet_diam.set(str(test.outlet_diameter_in))
            self._sv_num_outlets.set(test.num_outlets_flowing)

    def clear(self):
        for sv in (self._sv_static, self._sv_residual, self._sv_flow_gpm,
                   self._sv_pitot, self._sv_location, self._sv_hydrant_id,
                   self._sv_flow_hydrant_id, self._sv_notes):
            sv.set("")
        self._sv_test_date.set(datetime.now().strftime("%Y-%m-%d"))
        self._use_pitot.set(False)
        self._sv_outlet_type.set("smooth (0.90)")
        self._sv_outlet_diam.set("2.5")
        self._sv_num_outlets.set(1)


# ---------------------------------------------------------------------------
# System Demand Frame (combined site losses + sprinkler demand)
# ---------------------------------------------------------------------------

class SystemDemandFrame(ttk.LabelFrame):
    """Unified input for system demand analysis.

    Combines site piping losses and sprinkler demand into a single frame.
    Supports both simple (single pipe) and advanced (multi-segment) piping modes.

    The demand curve is plotted as 3 points:
      D1 (0 GPM): Elevation head only
      D2 (Sprinkler flow): All losses + sprinkler pressure
      D3 (Total flow): All losses at total flow (pass/fail point)
    """

    def __init__(self, parent, **kw):
        super().__init__(parent, text="System Demand Analysis (Optional)", **kw)

        self._enabled = tk.BooleanVar(value=False)
        self._demand_mode = tk.StringVar(value="direct")  # "direct" or "hazard"
        self._piping_mode = tk.StringVar(value="simple")  # "simple" or "segments"

        # Site piping vars (simple mode)
        self._sv_pipe_length = tk.StringVar(value="0")
        self._sv_pipe_diam = tk.StringVar(value="6")
        self._sv_elevation = tk.StringVar(value="0")
        self._sv_c_factor = tk.StringVar(value="120")

        # Sprinkler demand vars (direct)
        self._sv_sprinkler_flow = tk.StringVar()
        self._sv_sprinkler_pressure = tk.StringVar()
        self._sv_hose_stream = tk.StringVar(value="100")

        # Hazard-based vars
        self._sv_hazard_class = tk.StringVar()
        self._sv_design_area = tk.StringVar()
        self._sv_density = tk.StringVar()

        # Sprinkler calculator vars (for auto-calculating pressure)
        self._auto_calc_pressure = tk.BooleanVar(value=False)
        self._sv_sprinkler_k = tk.StringVar(value="5.6")
        self._sv_sprinkler_spacing = tk.StringVar(value="130")  # sq ft per sprinkler
        self._sv_calc_preview = tk.StringVar(value="")

        self._build_widgets()
        self._enabled.trace_add("write", self._toggle_enabled)
        self._demand_mode.trace_add("write", self._toggle_demand_mode)
        self._piping_mode.trace_add("write", self._toggle_piping_mode)
        self._sv_hazard_class.trace_add("write", self._on_hazard_selected)
        self._auto_calc_pressure.trace_add("write", self._toggle_auto_calc)
        # Trace for auto-calculation updates
        for sv in (self._sv_density, self._sv_sprinkler_k, self._sv_sprinkler_spacing):
            sv.trace_add("write", self._update_pressure_calc)
        self._toggle_enabled()

    def _build_widgets(self):
        pad = {"padx": 6, "pady": 2}

        ttk.Checkbutton(self, text="Enable Demand Analysis",
                         variable=self._enabled).grid(row=0, column=0, columnspan=3, sticky="w", **pad)

        # Main content frame
        self._content = ttk.Frame(self)
        self._content.grid(row=1, column=0, columnspan=3, sticky="nsew", padx=4)

        row = 0

        # === Site Piping Section ===
        piping_header = ttk.Frame(self._content)
        piping_header.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(4, 2))
        ttk.Label(piping_header, text="Site Piping",
                  font=("Segoe UI", 10, "bold")).pack(side="left")
        # Piping mode selector
        ttk.Radiobutton(piping_header, text="Simple",
                         variable=self._piping_mode, value="simple").pack(side="right", padx=(8, 0))
        ttk.Radiobutton(piping_header, text="Multi-Segment",
                         variable=self._piping_mode, value="segments").pack(side="right")
        row += 1

        # === Simple piping mode frame ===
        self._simple_frame = ttk.Frame(self._content)
        self._simple_frame.grid(row=row, column=0, columnspan=3, sticky="ew")
        srow = 0

        for label, sv, unit in [
            ("Pipe Length:", self._sv_pipe_length, "ft"),
            ("Pipe Diameter:", self._sv_pipe_diam, "in"),
            ("Elevation Diff:", self._sv_elevation, "ft (+ = uphill)"),
        ]:
            ttk.Label(self._simple_frame, text=label).grid(row=srow, column=0, sticky="e", **pad)
            ttk.Entry(self._simple_frame, textvariable=sv, width=8).grid(row=srow, column=1, sticky="w", **pad)
            ttk.Label(self._simple_frame, text=unit).grid(row=srow, column=2, sticky="w")
            srow += 1

        # C-factor
        c_labels = [f"{k.replace('_', ' ').title()} ({v:.0f})" for k, v in C_FACTORS.items()]
        ttk.Label(self._simple_frame, text="C-Factor:").grid(row=srow, column=0, sticky="e", **pad)
        self._c_combo = ttk.Combobox(self._simple_frame, textvariable=self._sv_c_factor,
                                      values=c_labels, width=20)
        self._c_combo.grid(row=srow, column=1, columnspan=2, sticky="w", **pad)
        self._c_combo.bind("<<ComboboxSelected>>", self._on_c_factor_selected)
        srow += 1

        # Standard Fittings (simple mode)
        ttk.Label(self._simple_frame, text="Fittings:",
                  font=("Segoe UI", 9)).grid(row=srow, column=0, sticky="nw", **pad)
        self._fittings = StandardFittingsWidget(self._simple_frame, self._sv_pipe_diam)
        self._fittings.grid(row=srow, column=1, columnspan=2, sticky="ew", **pad)
        srow += 1

        # Device Losses (simple mode)
        ttk.Label(self._simple_frame, text="Devices:",
                  font=("Segoe UI", 9)).grid(row=srow, column=0, sticky="nw", **pad)
        self._devices = DevicesListWidget(self._simple_frame)
        self._devices.grid(row=srow, column=1, columnspan=2, sticky="ew", **pad)
        row += 1

        # === Multi-segment piping mode frame ===
        self._segments_frame = ttk.Frame(self._content)
        self._segments_frame.grid(row=row, column=0, columnspan=3, sticky="ew")
        self._pipe_segments = PipeSegmentsListWidget(self._segments_frame)
        self._pipe_segments.pack(fill="both", expand=True)
        row += 1

        # === Sprinkler Demand Section ===
        ttk.Separator(self._content, orient="horizontal").grid(
            row=row, column=0, columnspan=3, sticky="ew", pady=8)
        row += 1

        ttk.Label(self._content, text="Sprinkler Demand",
                  font=("Segoe UI", 10, "bold")).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 2))
        row += 1

        # Mode selector
        mode_frame = ttk.Frame(self._content)
        mode_frame.grid(row=row, column=0, columnspan=3, sticky="w", padx=4)
        ttk.Radiobutton(mode_frame, text="Direct entry",
                         variable=self._demand_mode, value="direct").pack(side="left", padx=(0, 12))
        ttk.Radiobutton(mode_frame, text="NFPA 13 hazard",
                         variable=self._demand_mode, value="hazard").pack(side="left")
        self._mode_frame = mode_frame
        row += 1

        # Direct entry frame
        self._direct_frame = ttk.Frame(self._content)
        self._direct_frame.grid(row=row, column=0, columnspan=3, sticky="ew", padx=8)
        drow = 0
        ttk.Label(self._direct_frame, text="Sprinkler Flow:").grid(row=drow, column=0, sticky="e", **pad)
        ttk.Entry(self._direct_frame, textvariable=self._sv_sprinkler_flow, width=8).grid(
            row=drow, column=1, sticky="w", **pad)
        ttk.Label(self._direct_frame, text="GPM").grid(row=drow, column=2, sticky="w")
        drow += 1
        ttk.Label(self._direct_frame, text="Sprinkler Pressure:").grid(row=drow, column=0, sticky="e", **pad)
        ttk.Entry(self._direct_frame, textvariable=self._sv_sprinkler_pressure, width=8).grid(
            row=drow, column=1, sticky="w", **pad)
        ttk.Label(self._direct_frame, text="psi (at BOR)").grid(row=drow, column=2, sticky="w")
        row += 1

        # Hazard-based frame
        self._hazard_frame = ttk.Frame(self._content)
        self._hazard_frame.grid(row=row, column=0, columnspan=3, sticky="ew", padx=8)
        hrow = 0
        ttk.Label(self._hazard_frame, text="Hazard Class:").grid(row=hrow, column=0, sticky="e", **pad)
        hazard_labels = [hc.name for hc in NFPA13_HAZARD_CLASSES.values()]
        self._hazard_combo = ttk.Combobox(self._hazard_frame, textvariable=self._sv_hazard_class,
                                           values=hazard_labels, state="readonly", width=22)
        self._hazard_combo.grid(row=hrow, column=1, columnspan=2, sticky="w", **pad)
        hrow += 1
        self._hazard_info = ttk.Label(self._hazard_frame, text="",
                                       font=("Segoe UI", 8), foreground="gray", wraplength=200)
        self._hazard_info.grid(row=hrow, column=0, columnspan=3, sticky="w", **pad)
        hrow += 1
        ttk.Label(self._hazard_frame, text="Design Area:").grid(row=hrow, column=0, sticky="e", **pad)
        ttk.Entry(self._hazard_frame, textvariable=self._sv_design_area, width=8).grid(
            row=hrow, column=1, sticky="w", **pad)
        ttk.Label(self._hazard_frame, text="ft²").grid(row=hrow, column=2, sticky="w")
        hrow += 1
        ttk.Label(self._hazard_frame, text="Density:").grid(row=hrow, column=0, sticky="e", **pad)
        ttk.Entry(self._hazard_frame, textvariable=self._sv_density, width=8).grid(
            row=hrow, column=1, sticky="w", **pad)
        ttk.Label(self._hazard_frame, text="gpm/ft²").grid(row=hrow, column=2, sticky="w")
        hrow += 1

        # Auto-calculate pressure section
        ttk.Checkbutton(self._hazard_frame, text="Calculate pressure from K & spacing",
                        variable=self._auto_calc_pressure).grid(
            row=hrow, column=0, columnspan=3, sticky="w", **pad)
        hrow += 1

        # K-factor and spacing (for auto-calc)
        self._calc_frame = ttk.Frame(self._hazard_frame)
        self._calc_frame.grid(row=hrow, column=0, columnspan=3, sticky="ew", padx=12)
        crow = 0
        ttk.Label(self._calc_frame, text="Sprinkler K:").grid(row=crow, column=0, sticky="e", **pad)
        k_labels = [f"{s.name} (K={s.k_factor})" for s in SPRINKLER_K_FACTORS.values()]
        self._k_combo = ttk.Combobox(self._calc_frame, textvariable=self._sv_sprinkler_k,
                                      values=k_labels, width=22)
        self._k_combo.grid(row=crow, column=1, columnspan=2, sticky="w", **pad)
        self._k_combo.bind("<<ComboboxSelected>>", self._on_k_selected)
        crow += 1
        ttk.Label(self._calc_frame, text="Spacing:").grid(row=crow, column=0, sticky="e", **pad)
        ttk.Entry(self._calc_frame, textvariable=self._sv_sprinkler_spacing, width=8).grid(
            row=crow, column=1, sticky="w", **pad)
        ttk.Label(self._calc_frame, text="ft²/sprinkler").grid(row=crow, column=2, sticky="w")
        crow += 1
        self._calc_preview = ttk.Label(self._calc_frame, textvariable=self._sv_calc_preview,
                                        font=("Segoe UI", 8), foreground="#2ca02c")
        self._calc_preview.grid(row=crow, column=0, columnspan=3, sticky="w", **pad)
        hrow += 1

        # Manual pressure entry (shown when not auto-calculating)
        self._pressure_frame = ttk.Frame(self._hazard_frame)
        self._pressure_frame.grid(row=hrow, column=0, columnspan=3, sticky="ew")
        ttk.Label(self._pressure_frame, text="Sprinkler Pressure:").grid(row=0, column=0, sticky="e", **pad)
        ttk.Entry(self._pressure_frame, textvariable=self._sv_sprinkler_pressure, width=8).grid(
            row=0, column=1, sticky="w", **pad)
        ttk.Label(self._pressure_frame, text="psi").grid(row=0, column=2, sticky="w")
        row += 1

        # Hose stream (always visible when enabled)
        ttk.Separator(self._content, orient="horizontal").grid(
            row=row, column=0, columnspan=3, sticky="ew", pady=4)
        row += 1
        ttk.Label(self._content, text="Hose Stream:").grid(row=row, column=0, sticky="e", **pad)
        ttk.Entry(self._content, textvariable=self._sv_hose_stream, width=8).grid(
            row=row, column=1, sticky="w", **pad)
        ttk.Label(self._content, text="GPM").grid(row=row, column=2, sticky="w")

        self._content.columnconfigure(1, weight=1)

    def _on_c_factor_selected(self, _):
        text = self._sv_c_factor.get()
        try:
            val = text.split("(")[1].rstrip(")")
            self._sv_c_factor.set(val)
        except (IndexError, ValueError):
            pass

    def _on_hazard_selected(self, *_):
        name = self._sv_hazard_class.get()
        for key, hc in NFPA13_HAZARD_CLASSES.items():
            if hc.name == name:
                self._sv_design_area.set(str(hc.design_area_sqft))
                self._sv_density.set(str(hc.density_gpm_sqft))
                self._sv_hose_stream.set(str(hc.hose_stream_gpm))
                self._hazard_info.config(text=f"Examples: {hc.examples}")
                self._update_pressure_calc()
                break

    def _on_k_selected(self, _):
        """Parse K-factor from combobox selection like 'Standard K-5.6 (K=5.6)'."""
        text = self._sv_sprinkler_k.get()
        try:
            # Extract K value from format "Name (K=X.X)"
            k_val = text.split("K=")[1].rstrip(")")
            self._sv_sprinkler_k.set(k_val)
        except (IndexError, ValueError):
            pass
        self._update_pressure_calc()

    def _toggle_auto_calc(self, *_):
        """Toggle visibility of K-factor/spacing entry vs manual pressure entry."""
        if not self._enabled.get() or self._demand_mode.get() != "hazard":
            return
        if self._auto_calc_pressure.get():
            self._calc_frame.grid()
            self._pressure_frame.grid_remove()
            self._set_children_state(self._calc_frame, "normal")
            self._update_pressure_calc()
        else:
            self._calc_frame.grid_remove()
            self._pressure_frame.grid()
            self._set_children_state(self._pressure_frame, "normal")
            self._sv_calc_preview.set("")

    def _update_pressure_calc(self, *_):
        """Calculate sprinkler pressure from density, K-factor, and spacing."""
        if not self._auto_calc_pressure.get():
            return
        try:
            density = float(self._sv_density.get().strip())
            k_str = self._sv_sprinkler_k.get().strip()
            # Handle both raw number and "Name (K=X)" format
            if "K=" in k_str:
                k_factor = float(k_str.split("K=")[1].rstrip(")"))
            else:
                k_factor = float(k_str)
            spacing = float(self._sv_sprinkler_spacing.get().strip())

            if k_factor <= 0 or spacing <= 0:
                self._sv_calc_preview.set("")
                return

            # Flow per sprinkler = density * spacing
            flow_per_sprinkler = density * spacing
            # Pressure = (Q / K)^2
            pressure = (flow_per_sprinkler / k_factor) ** 2
            # Number of sprinklers in design area
            design_area_str = self._sv_design_area.get().strip()
            if design_area_str:
                design_area = float(design_area_str)
                num_sprinklers = int(design_area / spacing)
                self._sv_calc_preview.set(
                    f"{flow_per_sprinkler:.1f} GPM/head × {num_sprinklers} heads = "
                    f"{flow_per_sprinkler * num_sprinklers:.0f} GPM total\n"
                    f"Min pressure: {pressure:.1f} psi"
                )
            else:
                self._sv_calc_preview.set(
                    f"{flow_per_sprinkler:.1f} GPM/head @ {pressure:.1f} psi"
                )

            # Update the pressure field
            self._sv_sprinkler_pressure.set(f"{pressure:.1f}")

        except (ValueError, ZeroDivisionError):
            self._sv_calc_preview.set("")

    def _toggle_enabled(self, *_):
        enabled = self._enabled.get()
        state = "normal" if enabled else "disabled"
        self._set_children_state(self._content, state)
        if enabled:
            self._toggle_demand_mode()
            self._toggle_piping_mode()

    def _toggle_demand_mode(self, *_):
        if not self._enabled.get():
            return
        if self._demand_mode.get() == "direct":
            self._set_children_state(self._direct_frame, "normal")
            self._set_children_state(self._hazard_frame, "disabled")
        else:
            self._set_children_state(self._direct_frame, "disabled")
            self._set_children_state(self._hazard_frame, "normal")
            self._toggle_auto_calc()

    def _toggle_piping_mode(self, *_):
        if not self._enabled.get():
            return
        if self._piping_mode.get() == "simple":
            self._simple_frame.grid()
            self._segments_frame.grid_remove()
            self._set_children_state(self._simple_frame, "normal")
        else:
            self._simple_frame.grid_remove()
            self._segments_frame.grid()
            self._set_children_state(self._segments_frame, "normal")

    def _set_children_state(self, widget, state):
        for child in widget.winfo_children():
            try:
                child.configure(state=state)
            except tk.TclError:
                pass
            self._set_children_state(child, state)

    def is_enabled(self) -> bool:
        return self._enabled.get()

    def get_demand(self) -> SystemDemand:
        """Build and return a SystemDemand object from current inputs."""
        # Parse hose stream
        hose_str = self._sv_hose_stream.get().strip()
        hose = float(hose_str) if hose_str else 0.0

        # Build demand object based on piping mode
        if self._piping_mode.get() == "segments" and self._pipe_segments.has_segments():
            # Multi-segment mode
            demand = SystemDemand(
                pipe_segments=self._pipe_segments.get_segments(),
                hose_stream_gpm=hose,
            )
        else:
            # Simple single-pipe mode
            try:
                pipe_diam = float(self._sv_pipe_diam.get().strip())
            except ValueError:
                pipe_diam = 6.0

            # Parse C-factor
            c_str = self._sv_c_factor.get().strip()
            try:
                c_val = float(c_str)
            except ValueError:
                try:
                    c_val = float(c_str.split("(")[1].rstrip(")"))
                except (IndexError, ValueError):
                    c_val = 120.0

            fittings = self._fittings.get_fittings(pipe_diam)
            devices = self._devices.get_devices()

            demand = SystemDemand(
                pipe_length_ft=float(self._sv_pipe_length.get().strip() or "0"),
                pipe_diameter_in=pipe_diam,
                pipe_c_factor=c_val,
                elevation_diff_ft=float(self._sv_elevation.get().strip() or "0"),
                fittings=fittings,
                devices=devices,
                hose_stream_gpm=hose,
            )

        # Sprinkler demand (applies to both modes)
        mode = self._demand_mode.get()
        if mode == "direct":
            flow_str = self._sv_sprinkler_flow.get().strip()
            pres_str = self._sv_sprinkler_pressure.get().strip()
            if not flow_str:
                raise ValueError("Sprinkler flow (GPM) is required.")
            if not pres_str:
                raise ValueError("Sprinkler pressure (psi) is required.")
            demand.sprinkler_flow_gpm = float(flow_str)
            demand.sprinkler_pressure_psi = float(pres_str)
        else:
            name = self._sv_hazard_class.get()
            for key, hc in NFPA13_HAZARD_CLASSES.items():
                if hc.name == name:
                    demand.hazard_class = key
                    break
            if demand.hazard_class is None:
                raise ValueError("Please select a hazard classification.")
            area_str = self._sv_design_area.get().strip()
            dens_str = self._sv_density.get().strip()
            pres_str = self._sv_sprinkler_pressure.get().strip()
            demand.design_area_sqft = float(area_str) if area_str else None
            demand.density_gpm_sqft = float(dens_str) if dens_str else None
            demand.sprinkler_pressure_psi = float(pres_str) if pres_str else None

        return demand

    def set_demand(self, demand: SystemDemand):
        """Populate form from a SystemDemand object."""
        self._enabled.set(True)
        self._sv_hose_stream.set(str(demand.hose_stream_gpm))

        # Check if using multi-segment mode
        if demand.uses_segments():
            self._piping_mode.set("segments")
            self._pipe_segments.set_segments(demand.pipe_segments)
        else:
            self._piping_mode.set("simple")
            self._sv_pipe_length.set(str(demand.pipe_length_ft))
            self._sv_pipe_diam.set(str(demand.pipe_diameter_in))
            self._sv_elevation.set(str(demand.elevation_diff_ft))
            self._sv_c_factor.set(str(demand.pipe_c_factor))
            self._fittings.set_fittings(demand.fittings)
            self._devices.set_devices(demand.devices)

        # Sprinkler demand settings
        if demand.sprinkler_flow_gpm is not None:
            self._demand_mode.set("direct")
            self._sv_sprinkler_flow.set(str(demand.sprinkler_flow_gpm))
            if demand.sprinkler_pressure_psi:
                self._sv_sprinkler_pressure.set(str(demand.sprinkler_pressure_psi))
        elif demand.hazard_class:
            self._demand_mode.set("hazard")
            hc = NFPA13_HAZARD_CLASSES.get(demand.hazard_class)
            if hc:
                self._sv_hazard_class.set(hc.name)
            if demand.design_area_sqft:
                self._sv_design_area.set(str(demand.design_area_sqft))
            if demand.density_gpm_sqft:
                self._sv_density.set(str(demand.density_gpm_sqft))
            if demand.sprinkler_pressure_psi:
                self._sv_sprinkler_pressure.set(str(demand.sprinkler_pressure_psi))

    def clear(self):
        self._enabled.set(False)
        self._piping_mode.set("simple")
        self._sv_pipe_length.set("0")
        self._sv_pipe_diam.set("6")
        self._sv_elevation.set("0")
        self._sv_c_factor.set("120")
        self._sv_sprinkler_flow.set("")
        self._sv_sprinkler_pressure.set("")
        self._sv_hose_stream.set("100")
        self._sv_hazard_class.set("")
        self._sv_design_area.set("")
        self._sv_density.set("")
        self._fittings.clear()
        self._devices.clear()
        self._pipe_segments.clear()
        self._hazard_info.config(text="")


# ---------------------------------------------------------------------------
# Results frame
# ---------------------------------------------------------------------------

class ResultsFrame(ttk.LabelFrame):
    """Tabbed display of analysis results."""

    def __init__(self, parent, **kw):
        super().__init__(parent, text="Analysis Results", **kw)

        self._notebook = ttk.Notebook(self)
        self._notebook.pack(fill="both", expand=True, padx=4, pady=4)

        # Summary tab
        summary_frame = ttk.Frame(self._notebook)
        self._summary_text = tk.Text(summary_frame, height=10, wrap="word",
                                      font=("Consolas", 10), state="disabled",
                                      bg="#fafafa")
        summary_scroll = ttk.Scrollbar(summary_frame, command=self._summary_text.yview)
        self._summary_text.configure(yscrollcommand=summary_scroll.set)
        summary_scroll.pack(side="right", fill="y")
        self._summary_text.pack(fill="both", expand=True)
        self._notebook.add(summary_frame, text="Summary")

        # Available Flows tab
        flows_frame = ttk.Frame(self._notebook)
        cols = ("residual", "raw_flow", "adjusted_flow")
        self._flows_tree = ttk.Treeview(flows_frame, columns=cols, show="headings", height=6)
        self._flows_tree.heading("residual", text="Residual (psi)")
        self._flows_tree.heading("raw_flow", text="Raw Flow (GPM)")
        self._flows_tree.heading("adjusted_flow", text="Adjusted Flow (GPM)")
        self._flows_tree.column("residual", width=100, anchor="center")
        self._flows_tree.column("raw_flow", width=120, anchor="center")
        self._flows_tree.column("adjusted_flow", width=140, anchor="center")
        self._flows_tree.tag_configure("highlight", background="#e6f3ff", font=("Segoe UI", 10, "bold"))
        self._flows_tree.pack(fill="both", expand=True)
        self._notebook.add(flows_frame, text="Available Flows")

        # Site Losses tab
        site_frame = ttk.Frame(self._notebook)
        self._site_text = tk.Text(site_frame, height=10, wrap="word",
                                   font=("Consolas", 10), state="disabled",
                                   bg="#fafafa")
        self._site_text.pack(fill="both", expand=True)
        self._notebook.add(site_frame, text="Site Losses")

        # Sprinkler Demand tab
        demand_frame = ttk.Frame(self._notebook)
        self._demand_text = tk.Text(demand_frame, height=10, wrap="word",
                                     font=("Consolas", 10), state="disabled",
                                     bg="#fafafa")
        self._demand_text.pack(fill="both", expand=True)
        self._notebook.add(demand_frame, text="Demand Analysis")

    def display(self, results: FlowTestResults,
                residual_target_psi: float = 20.0,
                demand_results: Optional[DemandResults] = None):
        # Summary
        self._summary_text.configure(state="normal")
        self._summary_text.delete("1.0", "end")

        lines = []
        lines.append(f"  Test Flow (Qr):        {results.flow_gpm:,.1f} GPM  ({results.flow_source})")
        lines.append(f"  Static Pressure (Ps):  {results.static_pressure_psi:.1f} psi")
        lines.append(f"  Residual Pressure (Pr):{results.residual_pressure_psi:.1f} psi")
        lines.append(f"  Pressure Drop:         {results.pressure_drop_psi:.1f} psi ({results.pressure_drop_pct:.1f}%)")
        lines.append(f"  System K-factor:       {results.system_k_factor:.2f}")
        lines.append("")
        lines.append(f"  NFPA 291 Classification")
        lines.append(f"  Class:       {results.hydrant_class}")
        lines.append(f"  Color:       {results.hydrant_color}")

        # Show available flow at the configured residual target
        target_int = int(round(residual_target_psi))
        flow_at_target = results.available_flows.get(target_int, 0)
        lines.append(f"  Flow @ {target_int} psi:  {flow_at_target:,.0f} GPM")

        # Demand analysis summary
        if demand_results:
            lines.append("")
            lines.append("  System Demand Analysis")
            lines.append(f"  Total Demand:    {demand_results.total_demand_gpm:,.0f} GPM @ {demand_results.total_demand_pressure_psi:.0f} psi")
            if demand_results.is_adequate is not None:
                if demand_results.is_adequate:
                    lines.append(f"  Status:          PASS (+{demand_results.safety_margin_psi:.0f} psi margin)")
                else:
                    lines.append(f"  Status:          FAIL ({demand_results.safety_margin_psi:.0f} psi deficit)")

        if results.warnings:
            lines.append("")
            lines.append("  WARNINGS:")
            for w in results.warnings:
                lines.append(f"    {w}")

        self._summary_text.insert("1.0", "\n".join(lines))
        self._summary_text.configure(state="disabled")

        # Available Flows
        for item in self._flows_tree.get_children():
            self._flows_tree.delete(item)

        for target in sorted(STANDARD_RESIDUAL_TARGETS):
            raw = results.available_flows.get(target, "")
            raw_str = f"{raw:,.0f}" if raw != "" else ""
            tags = ("highlight",) if target == target_int else ()
            self._flows_tree.insert("", "end", values=(target, raw_str, ""), tags=tags)

        # Site Losses tab - now shows demand curve breakdown
        self._site_text.configure(state="normal")
        self._site_text.delete("1.0", "end")
        if demand_results:
            slines = []
            slines.append("  Loss Breakdown (at total demand flow)")
            slines.append("")
            slines.append(f"  Elevation:         {demand_results.elevation_loss_psi:>8.2f} psi")
            slines.append(f"  Pipe Friction:     {demand_results.pipe_friction_loss_psi:>8.2f} psi")
            slines.append(f"  Fittings Friction: {demand_results.fittings_friction_loss_psi:>8.2f} psi")
            slines.append(f"  Device Losses:     {demand_results.device_loss_psi:>8.2f} psi")
            slines.append(f"  Sprinkler Pressure:{demand_results.sprinkler_pressure_psi:>8.2f} psi")
            slines.append(f"  {'':->38}")
            slines.append(f"  Total Required:    {demand_results.total_demand_pressure_psi:>8.2f} psi")
            slines.append("")
            slines.append("  3-Point Demand Curve:")
            slines.append(f"    D1: {demand_results.d1.flow_gpm:>6.0f} GPM @ {demand_results.d1.pressure_psi:>5.1f} psi  ({demand_results.d1.description})")
            slines.append(f"    D2: {demand_results.d2.flow_gpm:>6.0f} GPM @ {demand_results.d2.pressure_psi:>5.1f} psi  ({demand_results.d2.description})")
            slines.append(f"    D3: {demand_results.d3.flow_gpm:>6.0f} GPM @ {demand_results.d3.pressure_psi:>5.1f} psi  ({demand_results.d3.description})")
            self._site_text.insert("1.0", "\n".join(slines))
        else:
            self._site_text.insert("1.0", "  Enable demand analysis to see loss breakdown.")
        self._site_text.configure(state="disabled")

        # Sprinkler Demand
        self._demand_text.configure(state="normal")
        self._demand_text.delete("1.0", "end")
        if demand_results:
            dlines = []
            # Header with pass/fail status
            if demand_results.is_adequate is not None:
                if demand_results.is_adequate:
                    dlines.append("  ========== SUPPLY ADEQUATE (PASS) ==========")
                else:
                    dlines.append("  ========== SUPPLY INADEQUATE (FAIL) ==========")
                dlines.append("")

            if demand_results.hazard_name:
                dlines.append(f"  Hazard Class:      {demand_results.hazard_name}")
            if demand_results.design_area_sqft > 0:
                dlines.append(f"  Design Area:       {demand_results.design_area_sqft:,.0f} ft²")
            if demand_results.density_gpm_sqft > 0:
                dlines.append(f"  Density:           {demand_results.density_gpm_sqft:.4f} gpm/ft²")
            dlines.append("")
            dlines.append(f"  Sprinkler Demand:  {demand_results.sprinkler_demand_gpm:,.0f} GPM")
            dlines.append(f"  Hose Stream:       {demand_results.hose_stream_gpm:,.0f} GPM")
            dlines.append(f"  {'':->38}")
            dlines.append(f"  Total Demand:      {demand_results.total_demand_gpm:,.0f} GPM")
            dlines.append(f"  Required Pressure: {demand_results.total_demand_pressure_psi:.0f} psi (at D3)")
            dlines.append("")

            if demand_results.supply_at_demand_flow_psi is not None:
                dlines.append(f"  Supply @ D3 Flow:  {demand_results.supply_at_demand_flow_psi:.0f} psi")
                if demand_results.safety_margin_psi is not None:
                    if demand_results.safety_margin_psi >= 0:
                        dlines.append(f"  Safety Margin:     +{demand_results.safety_margin_psi:.0f} psi")
                    else:
                        dlines.append(f"  Deficit:           {demand_results.safety_margin_psi:.0f} psi")

            if demand_results.warnings:
                dlines.append("")
                dlines.append("  WARNINGS:")
                for w in demand_results.warnings:
                    dlines.append(f"    {w}")

            self._demand_text.insert("1.0", "\n".join(dlines))
        else:
            self._demand_text.insert("1.0", "  Enable demand analysis to see results.")
        self._demand_text.configure(state="disabled")

    def clear(self):
        self._summary_text.configure(state="normal")
        self._summary_text.delete("1.0", "end")
        self._summary_text.configure(state="disabled")
        for item in self._flows_tree.get_children():
            self._flows_tree.delete(item)
        self._site_text.configure(state="normal")
        self._site_text.delete("1.0", "end")
        self._site_text.configure(state="disabled")
        self._demand_text.configure(state="normal")
        self._demand_text.delete("1.0", "end")
        self._demand_text.configure(state="disabled")


# ---------------------------------------------------------------------------
# Graph frame
# ---------------------------------------------------------------------------

class _AxisSettingsDialog(tk.Toplevel):
    """Dialog for setting x/y axis range."""

    def __init__(self, parent, ax, on_apply):
        super().__init__(parent)
        self.title("Axis Settings")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self._ax = ax
        self._on_apply = on_apply

        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()

        pad = {"padx": 6, "pady": 4}
        row = 0

        # X-axis
        ttk.Label(self, text="X-Axis (Flow GPM)",
                  font=("Segoe UI", 10, "bold")).grid(row=row, column=0,
                                                       columnspan=4, sticky="w", **pad)
        row += 1
        ttk.Label(self, text="Min:").grid(row=row, column=0, sticky="e", **pad)
        self._sv_xmin = tk.StringVar(value=f"{x_lo:.0f}")
        ttk.Entry(self, textvariable=self._sv_xmin, width=10).grid(
            row=row, column=1, sticky="w", **pad)
        ttk.Label(self, text="Max:").grid(row=row, column=2, sticky="e", **pad)
        self._sv_xmax = tk.StringVar(value=f"{x_hi:.0f}")
        ttk.Entry(self, textvariable=self._sv_xmax, width=10).grid(
            row=row, column=3, sticky="w", **pad)
        row += 1

        ttk.Separator(self, orient="horizontal").grid(
            row=row, column=0, columnspan=4, sticky="ew", pady=4)
        row += 1

        # Y-axis
        ttk.Label(self, text="Y-Axis (Pressure psi)",
                  font=("Segoe UI", 10, "bold")).grid(row=row, column=0,
                                                       columnspan=4, sticky="w", **pad)
        row += 1
        ttk.Label(self, text="Min:").grid(row=row, column=0, sticky="e", **pad)
        self._sv_ymin = tk.StringVar(value=f"{y_lo:.0f}")
        ttk.Entry(self, textvariable=self._sv_ymin, width=10).grid(
            row=row, column=1, sticky="w", **pad)
        ttk.Label(self, text="Max:").grid(row=row, column=2, sticky="e", **pad)
        self._sv_ymax = tk.StringVar(value=f"{y_hi:.0f}")
        ttk.Entry(self, textvariable=self._sv_ymax, width=10).grid(
            row=row, column=3, sticky="w", **pad)
        row += 1

        ttk.Separator(self, orient="horizontal").grid(
            row=row, column=0, columnspan=4, sticky="ew", pady=4)
        row += 1

        # Buttons
        btn_frame = ttk.Frame(self)
        btn_frame.grid(row=row, column=0, columnspan=4, pady=8)
        ttk.Button(btn_frame, text="Apply", command=self._apply).pack(
            side="left", padx=4)
        ttk.Button(btn_frame, text="Reset to Auto", command=self._reset).pack(
            side="left", padx=4)
        ttk.Button(btn_frame, text="Cancel", command=self.destroy).pack(
            side="left", padx=4)

        # Center on parent
        self.update_idletasks()
        px = parent.winfo_rootx() + parent.winfo_width() // 2 - self.winfo_width() // 2
        py = parent.winfo_rooty() + parent.winfo_height() // 2 - self.winfo_height() // 2
        self.geometry(f"+{px}+{py}")

    def _apply(self):
        try:
            xmin = float(self._sv_xmin.get())
            xmax = float(self._sv_xmax.get())
            ymin = float(self._sv_ymin.get())
            ymax = float(self._sv_ymax.get())
        except ValueError:
            messagebox.showerror("Invalid Input",
                                 "All values must be numbers.", parent=self)
            return
        if xmin >= xmax or ymin >= ymax:
            messagebox.showerror("Invalid Range",
                                 "Min must be less than Max.", parent=self)
            return
        self._on_apply(xmin, xmax, ymin, ymax)
        self.destroy()

    def _reset(self):
        self._on_apply(None, None, None, None)
        self.destroy()


class GraphFrame(ttk.Frame):
    """Embedded matplotlib graph showing the N^1.85 supply curve."""

    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)

        self._fig = Figure(figsize=(8, 5), dpi=100)
        self._ax = self._fig.add_subplot(111)

        self._canvas = FigureCanvasTkAgg(self._fig, master=self)
        self._toolbar = NavigationToolbar2Tk(self._canvas, self)

        # Add custom "Axis Settings" button to the toolbar
        self._axis_btn = ttk.Button(self._toolbar, text="Axis Settings",
                                     command=self._open_axis_settings, width=12)
        self._axis_btn.pack(side="left", padx=2)

        self._toolbar.pack(side="bottom", fill="x")
        self._canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        # Store last plot args so we can re-plot after axis reset
        self._last_results: Optional[FlowTestResults] = None
        self._last_adjusted: Optional[AdjustedSupplyResults] = None
        self._last_residual: float = 20.0
        self._manual_limits: Optional[tuple] = None  # (xmin, xmax, ymin, ymax)

        self._draw_empty()

    def _open_axis_settings(self):
        _AxisSettingsDialog(self.winfo_toplevel(), self._ax,
                            self._on_axis_applied)

    def _on_axis_applied(self, xmin, xmax, ymin, ymax):
        if xmin is None:
            # Reset to auto
            self._manual_limits = None
        else:
            self._manual_limits = (xmin, xmax, ymin, ymax)
        # Re-plot with current data (or just redraw empty)
        if self._last_results is not None:
            self.plot(self._last_results,
                      self._last_residual,
                      getattr(self, "_last_demand", None))
        else:
            self._draw_empty()

    def _draw_empty(self):
        self._ax.clear()
        self._ax.set_xscale("n185")
        self._ax.set_xlabel("Flow (GPM)", fontsize=11)
        self._ax.set_ylabel("Pressure (psi)", fontsize=11)
        self._ax.set_title("N$^{1.85}$ Water Supply Curve", fontsize=13, fontweight="bold")
        self._ax.grid(True, alpha=0.3, which="both")
        if self._manual_limits:
            self._ax.set_xlim(self._manual_limits[0], self._manual_limits[1])
            self._ax.set_ylim(self._manual_limits[2], self._manual_limits[3])
        else:
            self._ax.set_xlim(0, 5000)
            self._ax.set_ylim(0, 150)
        self._update_tick_visibility()
        self._ax.text(0.5, 0.5, "Enter data and click Calculate",
                      transform=self._ax.transAxes, ha="center", va="center",
                      fontsize=14, color="gray", alpha=0.6)
        self._fig.tight_layout()
        self._canvas.draw()

    def _update_tick_visibility(self):
        """Set x-axis ticks appropriate for the current view range.

        The 0 mark is always shown when visible. Non-zero ticks are
        independently spaced so that labels never overlap on the
        N^1.85 power axis.
        """
        x_lo, x_hi = self._ax.get_xlim()

        # All candidate tick positions
        all_ticks = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900,
                     1000, 1250, 1500, 1750, 2000, 2500, 3000,
                     3500, 4000, 4500, 5000, 6000, 7000, 8000, 9000, 10000]

        # Filter to visible range
        visible = [t for t in all_ticks if x_lo <= t <= x_hi]
        if not visible:
            return

        # Compute spacing threshold in N^1.85 space (3% of axis span)
        span = max(x_hi, 1) ** 1.85 - max(x_lo, 0) ** 1.85
        if span <= 0:
            span = 1.0
        min_gap = span * 0.03

        # 0 is always kept when visible; non-zero ticks are culled
        # independently so 0 doesn't eat a nearby tick's slot
        has_zero = visible[0] == 0
        non_zero = [t for t in visible if t > 0]

        kept: list[float] = []
        prev_pos = -float("inf")
        for t in non_zero:
            pos = t ** 1.85
            if pos - prev_pos >= min_gap:
                kept.append(t)
                prev_pos = pos

        if has_zero:
            kept.insert(0, 0)

        self._ax.set_xticks(kept)
        self._ax.tick_params(axis="x", rotation=45, labelsize=9)
        self._ax.xaxis.set_major_formatter(FuncFormatter(
            lambda x, _: f"{int(x):,}" if x >= 1 else "0"))

    @staticmethod
    def _find_curve_intersection(curve: list[tuple[float, float]],
                                  target_psi: float) -> Optional[float]:
        """Find the flow (GPM) where a supply curve crosses target_psi via
        linear interpolation between adjacent curve points."""
        for j in range(1, len(curve)):
            q_prev, p_prev = curve[j - 1]
            q_curr, p_curr = curve[j]
            if p_prev >= target_psi >= p_curr:
                if p_prev == p_curr:
                    return q_curr
                frac = (p_prev - target_psi) / (p_prev - p_curr)
                return q_prev + frac * (q_curr - q_prev)
        return None

    def plot(self, results: FlowTestResults,
             residual_target_psi: float = 20.0,
             demand_results: Optional[DemandResults] = None):
        # Remember args for re-plot after axis change
        self._last_results = results
        self._last_residual = residual_target_psi
        self._last_demand = demand_results

        self._ax.clear()

        # Use N^1.85 power scale on x-axis so supply curve is a straight line
        self._ax.set_xscale("n185")

        # Supply curve (blue)
        flows = [q for q, p in results.supply_curve]
        pressures = [p for q, p in results.supply_curve]
        self._ax.plot(flows, pressures, "#1f77b4", linewidth=2, label="Supply Curve")

        # Static pressure point
        self._ax.plot(0, results.static_pressure_psi, "ko", markersize=8, zorder=5,
                      label=f"Static: {results.static_pressure_psi:.0f} psi")

        # Test point
        self._ax.plot(results.flow_gpm, results.residual_pressure_psi, "bs",
                      markersize=8, zorder=5,
                      label=f"Test: {results.flow_gpm:,.0f} GPM @ {results.residual_pressure_psi:.0f} psi")

        # Residual pressure reference line (configurable AHJ minimum)
        self._ax.axhline(y=residual_target_psi, color="gray", linestyle="--",
                         linewidth=1, alpha=0.7,
                         label=f"{residual_target_psi:.0f} psi Residual")

        # Find and plot intersection at residual target
        intersect_q = self._find_curve_intersection(results.supply_curve, residual_target_psi)
        if intersect_q is not None:
            self._ax.plot(intersect_q, residual_target_psi, "D",
                          color="#1f77b4", markersize=10, zorder=6,
                          markeredgecolor="black", markeredgewidth=1,
                          label=f"Available: {intersect_q:,.0f} GPM @ {residual_target_psi:.0f} psi")
            self._ax.plot([intersect_q, intersect_q], [0, residual_target_psi],
                          color="#1f77b4", linestyle=":", linewidth=1, alpha=0.6)

        # 3-point demand curve (green, connects D1 -> D2 -> D3)
        if demand_results and demand_results.demand_curve:
            dq = [q for q, p in demand_results.demand_curve]
            dp = [p for q, p in demand_results.demand_curve]

            # Plot line connecting the 3 points
            self._ax.plot(dq, dp, "#2ca02c", linewidth=2, linestyle="-",
                          label="Demand Curve", zorder=4)

            # Plot markers for each demand point with labels (all same shape)
            for pt in [demand_results.d1, demand_results.d2, demand_results.d3]:
                self._ax.plot(pt.flow_gpm, pt.pressure_psi, "s",
                              color="#2ca02c", markersize=10, zorder=6,
                              markeredgecolor="black", markeredgewidth=1)
                # Label the point
                self._ax.annotate(
                    f"{pt.label}: {pt.flow_gpm:,.0f} GPM\n@ {pt.pressure_psi:.0f} psi",
                    xy=(pt.flow_gpm, pt.pressure_psi),
                    xytext=(8, 8), textcoords="offset points",
                    fontsize=8, color="#2ca02c",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor="#2ca02c", alpha=0.8),
                    zorder=9)

            # Pass/Fail indicator at D3
            if demand_results.is_adequate is not None:
                d3 = demand_results.d3
                if demand_results.is_adequate:
                    status = "PASS"
                    status_color = "#2ca02c"
                    margin_text = f"+{demand_results.safety_margin_psi:.0f} psi"
                else:
                    status = "FAIL"
                    status_color = "#d62728"
                    margin_text = f"{demand_results.safety_margin_psi:.0f} psi"
                self._ax.annotate(
                    f"{status}\n{margin_text}",
                    xy=(d3.flow_gpm, d3.pressure_psi),
                    xytext=(50, -20), textcoords="offset points",
                    fontsize=12, fontweight="bold", color=status_color,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor=status_color, alpha=0.9),
                    arrowprops=dict(arrowstyle="->", color=status_color),
                    zorder=10)

        # Axis limits
        if self._manual_limits:
            self._ax.set_xlim(self._manual_limits[0], self._manual_limits[1])
            self._ax.set_ylim(self._manual_limits[2], self._manual_limits[3])
        else:
            max_flow = max(flows)
            if demand_results and demand_results.demand_curve:
                max_flow = max(max_flow, max(q for q, p in demand_results.demand_curve))
            x_upper = max_flow * 1.1
            nice_bounds = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000,
                           6000, 7000, 8000, 10000]
            for nb in nice_bounds:
                if nb >= x_upper:
                    x_upper = nb
                    break
            self._ax.set_xlim(0, x_upper)
            self._ax.set_ylim(bottom=0, top=results.static_pressure_psi * 1.15)

        self._update_tick_visibility()

        self._ax.set_xlabel("Flow (GPM)", fontsize=11)
        self._ax.set_ylabel("Pressure (psi)", fontsize=11)
        self._ax.set_title("N$^{1.85}$ Water Supply vs Demand", fontsize=13, fontweight="bold")
        self._ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
        self._ax.grid(True, alpha=0.3, which="both")

        self._fig.tight_layout()
        self._canvas.draw()

    def clear(self):
        self._draw_empty()


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class FireFlowApp(tk.Tk):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.title("Fire Hydrant Flow Test Analyzer")
        self.geometry("1400x900")
        self.minsize(1000, 700)

        self._current_test_input: Optional[FlowTestInput] = None
        self._current_results: Optional[FlowTestResults] = None
        self._current_adjusted: Optional[AdjustedSupplyResults] = None
        self._sv_residual_target = tk.StringVar(value="20")

        style = ttk.Style()
        available = style.theme_names()
        if "vista" in available:
            style.theme_use("vista")
        elif "clam" in available:
            style.theme_use("clam")

        self._build_menu_bar()
        self._build_layout()
        self._bind_shortcuts()

    def _build_menu_bar(self):
        menubar = tk.Menu(self)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Load JSON...", command=self._on_load_test_json,
                              accelerator="Ctrl+O")
        file_menu.add_separator()
        file_menu.add_command(label="Save All as JSON...", command=self._on_save_json,
                              accelerator="Ctrl+S")
        file_menu.add_command(label="Export Supply Curve CSV...", command=self._on_export_csv)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.quit)
        menubar.add_cascade(label="File", menu=file_menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="About", command=self._on_about)
        menubar.add_cascade(label="Help", menu=help_menu)

        self.config(menu=menubar)

    def _build_layout(self):
        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=4, pady=4)

        # Left panel (scrollable inputs)
        left_scroll = ScrollableFrame(paned)
        paned.add(left_scroll, weight=0)

        self._flow_input_frame = FlowTestInputFrame(left_scroll.interior)
        self._flow_input_frame.pack(fill="x", padx=4, pady=(4, 2))

        # Minimum residual pressure (AHJ requirement)
        residual_frame = ttk.LabelFrame(left_scroll.interior, text="Minimum Residual Pressure")
        residual_frame.pack(fill="x", padx=4, pady=2)
        res_inner = ttk.Frame(residual_frame)
        res_inner.pack(fill="x", padx=6, pady=4)
        ttk.Label(res_inner, text="Required Residual:").pack(side="left")
        ttk.Entry(res_inner, textvariable=self._sv_residual_target,
                  width=6).pack(side="left", padx=(4, 2))
        ttk.Label(res_inner, text="psi").pack(side="left")
        ttk.Label(residual_frame,
                  text="Minimum allowable pressure per AHJ",
                  font=("Segoe UI", 8), foreground="gray").pack(padx=6, pady=(0, 4), anchor="w")

        # System demand (combined site losses + sprinkler demand)
        self._demand_frame = SystemDemandFrame(left_scroll.interior)
        self._demand_frame.pack(fill="x", padx=4, pady=2)

        calc_btn = ttk.Button(left_scroll.interior, text="Calculate",
                              command=self._on_calculate)
        calc_btn.pack(fill="x", padx=4, pady=(8, 4), ipady=6)

        # Right panel (graph + results)
        right_paned = ttk.PanedWindow(paned, orient="vertical")
        paned.add(right_paned, weight=1)

        self._graph_frame = GraphFrame(right_paned)
        right_paned.add(self._graph_frame, weight=3)

        self._results_frame = ResultsFrame(right_paned)
        right_paned.add(self._results_frame, weight=1)

    def _bind_shortcuts(self):
        self.bind("<Control-o>", lambda e: self._on_load_test_json())
        self.bind("<Control-s>", lambda e: self._on_save_json())
        self.bind("<Return>", lambda e: self._on_calculate())

    # --- Actions ---

    def _on_calculate(self):
        try:
            test_input = self._flow_input_frame.get_input()
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
            return

        try:
            results = analyze_flow_test(test_input)
        except ValueError as e:
            messagebox.showerror("Analysis Error", str(e))
            return

        self._current_test_input = test_input
        self._current_results = results

        # Parse residual target
        try:
            residual_target = float(self._sv_residual_target.get().strip())
        except ValueError:
            residual_target = 20.0

        # Process system demand if enabled (includes site losses + sprinkler)
        demand_results = None
        if self._demand_frame.is_enabled():
            try:
                demand_input = self._demand_frame.get_demand()
                # Calculate 3-point demand curve and check against supply
                demand_results = calculate_system_demand(demand_input, results.supply_curve)
            except ValueError as e:
                messagebox.showerror("Demand Input Error", str(e))
                return

        self._results_frame.display(results,
                                    residual_target_psi=residual_target,
                                    demand_results=demand_results)
        self._graph_frame.plot(results,
                               residual_target_psi=residual_target,
                               demand_results=demand_results)

        # Show warnings
        all_warnings = results.warnings[:]
        if demand_results:
            all_warnings.extend(demand_results.warnings)
        if all_warnings:
            messagebox.showwarning("Analysis Warnings", "\n\n".join(all_warnings))

    def _on_load_test_json(self):
        path = filedialog.askopenfilename(
            title="Load Test Data",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            with open(path) as f:
                data = json.load(f)

            # Detect format
            if "flow_test_input" in data:
                test = FlowTestInput(**data["flow_test_input"])
            elif "input" in data:
                test = FlowTestInput(**data["input"])
            else:
                test = FlowTestInput(**data)

            self._flow_input_frame.set_input(test)

            # Restore residual target if saved
            if "residual_target_psi" in data:
                self._sv_residual_target.set(str(data["residual_target_psi"]))

            # Restore system demand settings if saved
            if "system_demand" in data:
                sd = data["system_demand"]
                # Parse fittings
                fittings = [StandardFitting(**f) for f in sd.pop("fittings", [])]
                devices = [DeviceLoss(**d) for d in sd.pop("devices", [])]
                demand = SystemDemand(**sd, fittings=fittings, devices=devices)
                self._demand_frame.set_demand(demand)
        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    def _on_save_json(self):
        path = filedialog.asksaveasfilename(
            title="Save As JSON",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
        )
        if not path:
            return
        try:
            test_input = self._flow_input_frame.get_input()
            data: dict = {"flow_test_input": asdict(test_input)}

            try:
                data["residual_target_psi"] = float(self._sv_residual_target.get().strip())
            except ValueError:
                pass

            # Save system demand settings if enabled
            if self._demand_frame.is_enabled():
                try:
                    demand = self._demand_frame.get_demand()
                    data["system_demand"] = asdict(demand)
                except ValueError:
                    pass

            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            messagebox.showinfo("Saved", f"Data saved to:\n{path}")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))

    def _on_export_csv(self):
        if self._current_results is None:
            messagebox.showwarning("No Data", "Run a calculation first before exporting.")
            return
        path = filedialog.asksaveasfilename(
            title="Export Supply Curve CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not path:
            return
        try:
            export_curve_csv(self._current_results, Path(path))
            messagebox.showinfo("Exported", f"Supply curve exported to:\n{path}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def _on_about(self):
        messagebox.showinfo(
            "About",
            "Fire Hydrant Flow Test Analyzer\n"
            "N^1.85 Method (Hazen-Williams)\n\n"
            "Based on NFPA 291\n"
            "Freeman/Underwriters Flow Formula\n\n"
            "Calculation engine: fire_flow_test.py",
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    app = FireFlowApp()
    app.mainloop()


if __name__ == "__main__":
    main()
