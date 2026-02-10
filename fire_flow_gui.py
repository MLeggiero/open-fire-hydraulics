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
    SiteConditions,
    FittingLoss,
    DeviceLoss,
    AdjustedSupplyResults,
    analyze_flow_test,
    adjust_supply_curve,
    manual_adjust_supply_curve,
    calc_pitot_flow,
    load_from_json,
    load_site_from_json,
    export_results_json,
    export_curve_csv,
    OUTLET_COEFFICIENTS,
    C_FACTORS,
    STANDARD_RESIDUAL_TARGETS,
    STANDARD_OUTLET_DIAMETERS,
)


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
# Site conditions frame
# ---------------------------------------------------------------------------

class SiteConditionsFrame(ttk.LabelFrame):
    """Input form for site adjustment parameters.

    Supports two modes:
      - *Calculate*: detailed pipe / elevation / device parameters.
      - *Manual*: user enters a single total pressure loss (psi).
    """

    def __init__(self, parent, **kw):
        super().__init__(parent, text="Pressure Loss Adjustment (Optional)", **kw)

        self._enabled = tk.BooleanVar(value=False)
        # "calc" = detailed calculator, "manual" = flat psi entry
        self._mode = tk.StringVar(value="calc")
        self._sv_manual_loss = tk.StringVar()

        self._sv_pipe_length = tk.StringVar()
        self._sv_pipe_diam = tk.StringVar()
        self._sv_elevation = tk.StringVar()
        self._sv_c_factor = tk.StringVar(value="120.0")

        self._build_widgets()
        self._enabled.trace_add("write", self._toggle_enabled)
        self._mode.trace_add("write", self._toggle_mode)
        self._toggle_enabled()

    def _build_widgets(self):
        pad = {"padx": 6, "pady": 2}

        ttk.Checkbutton(self, text="Enable Pressure Loss Adjustment",
                         variable=self._enabled).grid(row=0, column=0, columnspan=3, sticky="w", **pad)

        # --- Mode selector ---
        mode_frame = ttk.Frame(self)
        mode_frame.grid(row=1, column=0, columnspan=3, sticky="w", padx=16)
        self._rb_calc = ttk.Radiobutton(mode_frame, text="Calculate from site piping",
                                         variable=self._mode, value="calc")
        self._rb_calc.pack(side="left", padx=(0, 12))
        self._rb_manual = ttk.Radiobutton(mode_frame, text="Manual total loss",
                                           variable=self._mode, value="manual")
        self._rb_manual.pack(side="left")
        self._mode_frame = mode_frame

        # --- Manual loss entry ---
        self._manual_frame = ttk.Frame(self)
        self._manual_frame.grid(row=2, column=0, columnspan=3, sticky="ew", padx=16)

        ttk.Label(self._manual_frame, text="Total Pressure Loss:").grid(
            row=0, column=0, sticky="e", **pad)
        ttk.Entry(self._manual_frame, textvariable=self._sv_manual_loss,
                  width=10).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(self._manual_frame, text="psi").grid(row=0, column=2, sticky="w")
        ttk.Label(self._manual_frame,
                  text="Overall loss between hydrant and point of use",
                  font=("Segoe UI", 8), foreground="gray").grid(
            row=1, column=0, columnspan=3, sticky="w", **pad)

        # --- Detailed calculator fields ---
        self._fields_frame = ttk.Frame(self)
        self._fields_frame.grid(row=3, column=0, columnspan=3, sticky="ew")

        row = 0
        for label, sv, unit in [
            ("Pipe Length *:", self._sv_pipe_length, "ft"),
            ("Pipe Diameter *:", self._sv_pipe_diam, "in"),
            ("Elevation Diff *:", self._sv_elevation, "ft"),
        ]:
            ttk.Label(self._fields_frame, text=label).grid(row=row, column=0, sticky="e", **pad)
            ttk.Entry(self._fields_frame, textvariable=sv, width=10).grid(row=row, column=1, sticky="w", **pad)
            ttk.Label(self._fields_frame, text=unit).grid(row=row, column=2, sticky="w")
            row += 1

        # C-factor with combobox
        c_labels = [f"{k.replace('_', ' ').title()} ({v:.0f})" for k, v in C_FACTORS.items()]
        ttk.Label(self._fields_frame, text="C-Factor:").grid(row=row, column=0, sticky="e", **pad)
        self._c_combo = ttk.Combobox(self._fields_frame, textvariable=self._sv_c_factor,
                                      values=c_labels, width=24)
        self._c_combo.grid(row=row, column=1, columnspan=2, sticky="w", **pad)
        self._c_combo.bind("<<ComboboxSelected>>", self._on_c_factor_selected)
        row += 1

        # Fittings
        ttk.Label(self._fields_frame, text="Fittings:",
                  font=("Segoe UI", 9, "bold")).grid(row=row, column=0, sticky="nw", **pad)
        self._fittings = FittingsListWidget(self._fields_frame)
        self._fittings.grid(row=row, column=1, columnspan=2, sticky="ew", **pad)
        row += 1

        # Devices
        ttk.Label(self._fields_frame, text="Devices:",
                  font=("Segoe UI", 9, "bold")).grid(row=row, column=0, sticky="nw", **pad)
        self._devices = DevicesListWidget(self._fields_frame)
        self._devices.grid(row=row, column=1, columnspan=2, sticky="ew", **pad)

        self._fields_frame.columnconfigure(1, weight=1)

    def _on_c_factor_selected(self, _):
        # Extract numeric value from label like "Pvc (150)"
        text = self._sv_c_factor.get()
        try:
            val = text.split("(")[1].rstrip(")")
            self._sv_c_factor.set(val)
        except (IndexError, ValueError):
            pass

    def _toggle_enabled(self, *_):
        enabled = self._enabled.get()
        if enabled:
            self._set_children_state(self._mode_frame, "normal")
            self._toggle_mode()
        else:
            self._set_children_state(self._mode_frame, "disabled")
            self._set_children_state(self._manual_frame, "disabled")
            self._set_children_state(self._fields_frame, "disabled")

    def _toggle_mode(self, *_):
        if not self._enabled.get():
            return
        if self._mode.get() == "manual":
            self._set_children_state(self._manual_frame, "normal")
            self._set_children_state(self._fields_frame, "disabled")
        else:
            self._set_children_state(self._manual_frame, "disabled")
            self._set_children_state(self._fields_frame, "normal")

    def _set_children_state(self, widget, state):
        for child in widget.winfo_children():
            try:
                child.configure(state=state)
            except tk.TclError:
                pass
            self._set_children_state(child, state)

    def is_enabled(self) -> bool:
        return self._enabled.get()

    def get_mode(self) -> str:
        """Return 'calc' or 'manual'."""
        return self._mode.get()

    def get_manual_loss(self) -> float:
        """Return the manual total pressure loss in psi."""
        val = self._sv_manual_loss.get().strip()
        if not val:
            raise ValueError("Total pressure loss (psi) is required in manual mode.")
        return float(val)

    def get_site(self) -> Optional[SiteConditions]:
        if not self._enabled.get():
            return None

        pl = self._sv_pipe_length.get().strip()
        pd = self._sv_pipe_diam.get().strip()
        el = self._sv_elevation.get().strip()
        if not pl:
            raise ValueError("Pipe length is required for site adjustment.")
        if not pd:
            raise ValueError("Pipe diameter is required for site adjustment.")
        if not el:
            raise ValueError("Elevation difference is required for site adjustment.")

        c_str = self._sv_c_factor.get().strip()
        try:
            c_val = float(c_str)
        except ValueError:
            # Try extracting from label format
            try:
                c_val = float(c_str.split("(")[1].rstrip(")"))
            except (IndexError, ValueError):
                raise ValueError(f"Invalid C-factor value: {c_str}")

        return SiteConditions(
            pipe_length_ft=float(pl),
            pipe_diameter_in=float(pd),
            elevation_diff_ft=float(el),
            pipe_c_factor=c_val,
            fittings=self._fittings.get_fittings(),
            devices=self._devices.get_devices(),
        )

    def set_site(self, site: SiteConditions):
        self._enabled.set(True)
        self._mode.set("calc")
        self._sv_pipe_length.set(str(site.pipe_length_ft))
        self._sv_pipe_diam.set(str(site.pipe_diameter_in))
        self._sv_elevation.set(str(site.elevation_diff_ft))
        self._sv_c_factor.set(str(site.pipe_c_factor))
        self._fittings.set_fittings(site.fittings)
        self._devices.set_devices(site.devices)

    def set_manual_loss(self, loss_psi: float):
        self._enabled.set(True)
        self._mode.set("manual")
        self._sv_manual_loss.set(str(loss_psi))

    def clear(self):
        self._enabled.set(False)
        self._mode.set("calc")
        self._sv_manual_loss.set("")
        self._sv_pipe_length.set("")
        self._sv_pipe_diam.set("")
        self._sv_elevation.set("")
        self._sv_c_factor.set("120.0")
        self._fittings.clear()
        self._devices.clear()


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

    def display(self, results: FlowTestResults,
                adjusted: Optional[AdjustedSupplyResults] = None,
                residual_target_psi: float = 20.0,
                adjustment_label: str = "adjusted"):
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
        lines.append(f"  Flow @ {target_int} psi (hydrant):  {flow_at_target:,.0f} GPM")
        if adjusted and target_int in adjusted.adjusted_available_flows:
            adj_flow = adjusted.adjusted_available_flows[target_int]
            lines.append(f"  Flow @ {target_int} psi ({adjustment_label}): {adj_flow:,.0f} GPM")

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
            adj_val = ""
            if adjusted and target in adjusted.adjusted_available_flows:
                adj_val = f"{adjusted.adjusted_available_flows[target]:,.0f}"
            raw_str = f"{raw:,.0f}" if raw != "" else ""
            tags = ("highlight",) if target == target_int else ()
            self._flows_tree.insert("", "end", values=(target, raw_str, adj_val), tags=tags)

        # Site Losses
        self._site_text.configure(state="normal")
        self._site_text.delete("1.0", "end")
        if adjusted:
            slines = []
            is_manual = (adjusted.elevation_loss_psi == 0.0
                         and adjusted.friction_loss_at_test_flow_psi == 0.0
                         and adjusted.device_loss_at_test_flow_psi == 0.0
                         and adjusted.total_loss_at_test_flow_psi != 0.0)
            if is_manual:
                slines.append(f"  Mode:              Manual Entry")
                slines.append(f"  Total Loss:        {adjusted.total_loss_at_test_flow_psi:>8.2f} psi")
                slines.append(f"  (constant across all flows)")
            else:
                slines.append(f"  Mode:              Site Calculator")
                slines.append(f"  Elevation Loss:    {adjusted.elevation_loss_psi:>8.2f} psi")
                slines.append(f"  Pipe Friction:     {adjusted.friction_loss_at_test_flow_psi:>8.2f} psi")
                slines.append(f"  Device Losses:     {adjusted.device_loss_at_test_flow_psi:>8.2f} psi")
                slines.append(f"  {'':->38}")
                slines.append(f"  Total Loss:        {adjusted.total_loss_at_test_flow_psi:>8.2f} psi")
                slines.append(f"  (at test flow of {results.flow_gpm:,.1f} GPM)")
            if adjusted.warnings:
                slines.append("")
                for w in adjusted.warnings:
                    slines.append(f"  WARNING: {w}")
            self._site_text.insert("1.0", "\n".join(slines))
        else:
            self._site_text.insert("1.0", "  Enable pressure loss adjustment to see losses.")
        self._site_text.configure(state="disabled")

    def clear(self):
        self._summary_text.configure(state="normal")
        self._summary_text.delete("1.0", "end")
        self._summary_text.configure(state="disabled")
        for item in self._flows_tree.get_children():
            self._flows_tree.delete(item)
        self._site_text.configure(state="normal")
        self._site_text.delete("1.0", "end")
        self._site_text.configure(state="disabled")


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
            self.plot(self._last_results, self._last_adjusted,
                      self._last_residual,
                      getattr(self, "_last_adj_label", "Adjusted Supply"))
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
             adjusted: Optional[AdjustedSupplyResults] = None,
             residual_target_psi: float = 20.0,
             adjustment_label: str = "Adjusted Supply"):
        # Remember args for re-plot after axis change
        self._last_results = results
        self._last_adjusted = adjusted
        self._last_residual = residual_target_psi
        self._last_adj_label = adjustment_label

        self._ax.clear()

        # Use N^1.85 power scale on x-axis so supply curve is a straight line
        self._ax.set_xscale("n185")

        # Raw supply curve
        flows = [q for q, p in results.supply_curve]
        pressures = [p for q, p in results.supply_curve]
        self._ax.plot(flows, pressures, "#1f77b4", linewidth=2, label="Supply Curve (at hydrant)")

        # Adjusted supply curve
        if adjusted:
            adj_flows = [q for q, p in adjusted.adjusted_curve]
            adj_pressures = [p for q, p in adjusted.adjusted_curve]
            self._ax.plot(adj_flows, adj_pressures, "#d62728", linewidth=2,
                          label=adjustment_label)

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

        # Find and plot intersection point(s) at the residual target
        # Use adjusted curve if available, otherwise raw curve
        if adjusted:
            intersect_q = self._find_curve_intersection(
                adjusted.adjusted_curve, residual_target_psi)
            marker_color = "#d62728"
            int_label = "Adjusted"
        else:
            intersect_q = self._find_curve_intersection(
                results.supply_curve, residual_target_psi)
            marker_color = "#1f77b4"
            int_label = "Hydrant"

        if intersect_q is not None:
            self._ax.plot(intersect_q, residual_target_psi, "D",
                          color=marker_color, markersize=10, zorder=6,
                          markeredgecolor="black", markeredgewidth=1,
                          label=f"Available ({int_label}): {intersect_q:,.0f} GPM @ {residual_target_psi:.0f} psi")
            # Dashed drop-lines from the intersection to the axes
            self._ax.plot([intersect_q, intersect_q],
                          [0, residual_target_psi],
                          color=marker_color, linestyle=":", linewidth=1, alpha=0.6)

        # Also show raw curve intersection if adjusted is present (secondary)
        if adjusted:
            raw_q = self._find_curve_intersection(
                results.supply_curve, residual_target_psi)
            if raw_q is not None:
                self._ax.plot(raw_q, residual_target_psi, "D",
                              color="#1f77b4", markersize=8, zorder=6,
                              markeredgecolor="black", markeredgewidth=1,
                              label=f"Available (Hydrant): {raw_q:,.0f} GPM @ {residual_target_psi:.0f} psi")

        # Axis limits
        if self._manual_limits:
            self._ax.set_xlim(self._manual_limits[0], self._manual_limits[1])
            self._ax.set_ylim(self._manual_limits[2], self._manual_limits[3])
        else:
            # Auto-compute: extend x beyond the max curve flow for readability
            max_flow = max(flows)
            if adjusted:
                max_flow = max(max_flow, max(adj_flows))
            x_upper = max_flow * 1.1
            nice_bounds = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000,
                           6000, 7000, 8000, 10000]
            for nb in nice_bounds:
                if nb >= x_upper:
                    x_upper = nb
                    break
            self._ax.set_xlim(0, x_upper)
            self._ax.set_ylim(bottom=0, top=results.static_pressure_psi * 1.15)

        # Dynamic tick selection based on current view range
        self._update_tick_visibility()

        # Formatting
        self._ax.set_xlabel("Flow (GPM)", fontsize=11)
        self._ax.set_ylabel("Pressure (psi)", fontsize=11)
        self._ax.set_title("N$^{1.85}$ Water Supply Curve", fontsize=13, fontweight="bold")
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
        file_menu.add_command(label="Load Test Data JSON...", command=self._on_load_test_json,
                              accelerator="Ctrl+O")
        file_menu.add_command(label="Load Site Conditions JSON...", command=self._on_load_site_json)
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

        self._site_frame = SiteConditionsFrame(left_scroll.interior)
        self._site_frame.pack(fill="x", padx=4, pady=2)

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
        self._current_adjusted = None

        adjusted = None
        adj_label = "Adjusted Supply"
        if self._site_frame.is_enabled():
            mode = self._site_frame.get_mode()
            try:
                if mode == "manual":
                    loss = self._site_frame.get_manual_loss()
                    adjusted = manual_adjust_supply_curve(results, loss)
                    adj_label = f"Adjusted Supply (-{loss:.0f} psi)"
                else:
                    site = self._site_frame.get_site()
                    if site is not None:
                        adjusted = adjust_supply_curve(results, site)
                        adj_label = "Adjusted Supply (at BOR)"
            except ValueError as e:
                messagebox.showerror("Site Input Error", str(e))
                return
            self._current_adjusted = adjusted

        # Parse residual target
        try:
            residual_target = float(self._sv_residual_target.get().strip())
        except ValueError:
            residual_target = 20.0

        # Short label for results summary text
        adj_short = "BOR" if adj_label.endswith("(at BOR)") else "adjusted"
        self._results_frame.display(results, adjusted,
                                    residual_target_psi=residual_target,
                                    adjustment_label=adj_short)
        self._graph_frame.plot(results, adjusted,
                               residual_target_psi=residual_target,
                               adjustment_label=adj_label)

        # Show warnings
        all_warnings = results.warnings[:]
        if adjusted:
            all_warnings.extend(adjusted.warnings)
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
                # Restore adjustment settings
                adj_mode = data.get("adjustment_mode", "calc")
                if adj_mode == "manual" and "manual_loss_psi" in data:
                    self._site_frame.set_manual_loss(data["manual_loss_psi"])
                elif data.get("site_conditions"):
                    sc = data["site_conditions"]
                    fittings = [FittingLoss(**f) for f in sc.pop("fittings", [])]
                    devices = [DeviceLoss(**d) for d in sc.pop("devices", [])]
                    site = SiteConditions(**sc, fittings=fittings, devices=devices)
                    self._site_frame.set_site(site)
            elif "input" in data:
                test = FlowTestInput(**data["input"])
            else:
                test = FlowTestInput(**data)

            self._flow_input_frame.set_input(test)

            # Restore residual target if saved
            if "residual_target_psi" in data:
                self._sv_residual_target.set(str(data["residual_target_psi"]))
        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    def _on_load_site_json(self):
        path = filedialog.askopenfilename(
            title="Load Site Conditions",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            site = load_site_from_json(Path(path))
            self._site_frame.set_site(site)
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

            if self._site_frame.is_enabled():
                mode = self._site_frame.get_mode()
                data["adjustment_mode"] = mode
                if mode == "manual":
                    try:
                        data["manual_loss_psi"] = self._site_frame.get_manual_loss()
                    except ValueError:
                        pass
                else:
                    site = self._site_frame.get_site()
                    if site:
                        data["site_conditions"] = asdict(site)

            try:
                data["residual_target_psi"] = float(self._sv_residual_target.get().strip())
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
