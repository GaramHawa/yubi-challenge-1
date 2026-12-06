"""Plain deterministic SVG polyline generators for Market and Demand UI charts."""

from __future__ import annotations

from typing import Any


def build_curve_svg(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Build plain SVG coordinates (60..650 x, 20..180 y) for a yield curve."""
    if not nodes:
        return {"svg_points": "", "svg_dots": [], "x_max_lbl": "0", "y_min_lbl": "0", "y_max_lbl": "0"}
    xs = [float(n["tenor_num"]) for n in nodes]
    ys = [float(n["rate_pct_num"]) for n in nodes]
    x_min, x_max = 0.0, max(xs) if max(xs) > 0 else 1.0
    y_min = min(ys)
    y_max = max(ys)
    if abs(y_max - y_min) < 1e-6:
        y_min -= 0.5
        y_max += 0.5

    pts: list[str] = []
    dots: list[dict[str, float]] = []
    for xv, yv in zip(xs, ys, strict=True):
        px = 60.0 + ((xv - x_min) / (x_max - x_min)) * 590.0
        py = 180.0 - ((yv - y_min) / (y_max - y_min)) * 160.0
        pts.append(f"{px:.1f},{py:.1f}")
        dots.append({"x": round(px, 1), "y": round(py, 1)})

    return {
        "svg_points": " ".join(pts),
        "svg_dots": dots,
        "x_max_lbl": f"{x_max:.1f}",
        "y_min_lbl": f"{y_min:.2f}",
        "y_max_lbl": f"{y_max:.2f}",
    }


def build_demand_svgs(demand_curve: list[dict[str, Any]]) -> dict[str, str]:
    """Build plain SVG step coordinates for cumulative demand and proceeds curves."""
    if not demand_curve:
        return {
            "demand_step_points": "",
            "proceeds_points": "",
            "p_min_lbl": "0",
            "p_max_lbl": "0",
            "q_max_lbl": "0",
            "r_max_lbl": "0",
        }
    ps = [float(pt["price"]) for pt in demand_curve]
    qs = [float(pt["cumulative_demand"]) for pt in demand_curve]
    rs = [float(pt["proceeds"]) for pt in demand_curve]
    p_min, p_max = min(ps), max(ps)
    if abs(p_max - p_min) < 1e-9:
        p_min -= 1.0
        p_max += 1.0
    q_max = max(qs) if max(qs) > 0 else 1.0
    r_max = max(rs) if max(rs) > 0 else 1.0

    def map_x(p: float) -> float:
        return 60.0 + ((p - p_min) / (p_max - p_min)) * 590.0

    step_pts: list[str] = []
    proc_pts: list[str] = []
    for i, (pv, qv, rv) in enumerate(zip(ps, qs, rs, strict=True)):
        px = map_x(pv)
        py_q = 180.0 - (qv / q_max) * 160.0
        if i > 0:
            prev_q = 180.0 - (qs[i - 1] / q_max) * 160.0
            step_pts.append(f"{px:.1f},{prev_q:.1f}")
        step_pts.append(f"{px:.1f},{py_q:.1f}")

        py_r = 120.0 - (rv / r_max) * 105.0
        proc_pts.append(f"{px:.1f},{py_r:.1f}")

    return {
        "demand_step_points": " ".join(step_pts),
        "proceeds_points": " ".join(proc_pts),
        "p_min_lbl": f"{p_min:.2f}",
        "p_max_lbl": f"{p_max:.2f}",
        "q_max_lbl": f"{q_max:.0f}",
        "r_max_lbl": f"{r_max:.0f}",
    }
