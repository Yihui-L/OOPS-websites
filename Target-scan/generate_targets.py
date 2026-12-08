"""Generate target demonstrations from the archived numerical mapping methods.

Only pure numerical functions are extracted with AST. No VMEC/DESC solve,
Boozer transform, optimizer, or simulated equilibrium is used here.
"""
import ast
import csv
import hashlib
import json
import platform
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "Source-Code"


def numerical_sources():
    src = SOURCE / "OOPS-SIMSOPT-lyh/mapping.py"
    tree = ast.parse(src.read_text())
    classes = []
    names = {"_HiddenSymmetryMappingBase", "OOPSMappingOmnigenity", "LCFormMappingOmnigenity"}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name not in names:
            continue
        keep = []
        for method in node.body:
            if not isinstance(method, ast.FunctionDef):
                continue
            if method.name.startswith(("_eval_", "_map_", "_intermediate_")) or method.name in {
                "_sine_series", "_fold_0_pi", "_validate_iota", "_iota_eff",
                "_effective_to_boozer", "_oops_effective_to_boozer", "_target_B",
            }:
                keep.append(method)
        node.body = keep
        if node.name == "_HiddenSymmetryMappingBase":
            node.bases = []
        classes.append(node)
    env = {"np": np}
    exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])), str(src), "exec"), env)

    desc = SOURCE / "OOPS-DESC-lyh/_omnigenity-com.py"
    functions = []
    for node in ast.parse(desc.read_text()).body:
        if isinstance(node, ast.FunctionDef) and (
            node.name.startswith(("_eval_", "_map_")) or node.name in {
                "_generate_S_shape", "_fold_eta_LCForm", "_effective_to_boozer_LCForm",
                "_omnigenity_mapping_LandremanForm",
            }
        ):
            node.decorator_list = []
            functions.append(node)
    denv = {"np": np, "jnp": np,
            "cond": lambda pred, yes, no, operand=None: (yes if bool(pred) else no)(operand),
            "switch": lambda index, branches, *args: branches[int(index)](*args)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), str(desc), "exec"), denv)
    return env, denv


def lc_distance(x, params):
    """D(xpoint)=pi and D(pi)=0, with xpoint explicitly passed in D_list."""
    return np.pi * (np.pi - x) / (np.pi - params[0])


def desc_mapping(form, kind, topology, eta, alpha, obj, coeffs, denv):
    m, n = obj.helicity_m, obj.helicity_n
    if form == "OOPS":
        prefix = {"TO": "toroidal", "PO": "poloidal", "HO": "helical"}[topology]
        if kind == "PS":
            return denv[f"_map_{prefix}_PS_OOPS"](eta, alpha, obj.nfp, coeffs["F_list"][0])
        args = [eta, alpha, obj.iota, obj.nfp, coeffs["S_list"][0], coeffs["D_list"][0]]
        if kind == "pwO":
            args.append(coeffs["P_list"][0])
        return denv[f"_map_{prefix}_{'pwO_' if kind == 'pwO' else ''}OOPS"](*args)
    nt, ne = eta.shape
    grid = SimpleNamespace(
        NFP=obj.nfp, num_rho=1, num_theta=nt, num_zeta=ne,
        nodes=np.column_stack((np.zeros(eta.size), alpha.ravel(), eta.ravel()/obj.nfp)),
        unique_theta_idx=np.arange(0, eta.size, ne), unique_zeta_idx=np.arange(ne),
    )
    return denv["_omnigenity_mapping_LandremanForm"](
        m, n, np.array([obj.iota]), coeffs["S_list"][0], coeffs["D_list"][0],
        None, obj.D_func, grid, stell_type=kind, xpoint=obj.xpoint,
        F_list=coeffs["F_list"][0], F_func=None,
    )


def generate():
    env, denv = numerical_sources()
    (HERE / "figures").mkdir(exist_ok=True)
    (HERE / "data").mkdir(exist_ok=True)
    rows = []
    np.seterr(all="raise")
    for form in ["OOPS", "LCForm"]:
        cls = env[f"{form}MappingOmnigenity"]
        for kind in ["QO", "pwO", "PS"]:
            for topology, helicity in [("TO", (1, 0)), ("PO", (0, 1)), ("HO", (1, 1))]:
                amplitudes = {"TO": [.01, .025, .04], "PO": [.1, .2, .3], "HO": [.06, .12, .18]}[topology]
                if kind == "PS":
                    amplitudes = [.1, .25, .4]
                for level, amplitude in enumerate(amplitudes, 1):
                    obj = object.__new__(cls)
                    obj.helicity_m, obj.helicity_n = helicity
                    obj.nfp, obj.iota = 3, .7
                    obj.stell_type = kind
                    obj.xpoint = (.4 if form == "OOPS" else .35)*np.pi if kind == "pwO" else None
                    obj.S_func = obj.D_func = obj.P_func = obj.F_func = None
                    obj.theta_shift = obj.zeta_shift = 0.
                    if form == "LCForm" and kind == "pwO":
                        obj.D_func = lc_distance
                    coeffs = {"S_list": np.array([[amplitude]]), "D_list": np.array([[obj.xpoint or 0.]]),
                              "P_list": np.array([[-.6]]), "F_list": np.array([[amplitude]])}
                    if form == "OOPS":
                        lo, hi = (-obj.xpoint, obj.xpoint) if kind == "pwO" else (-np.pi, np.pi)
                    else:
                        lo, hi = (obj.xpoint, 2*np.pi-obj.xpoint) if kind == "pwO" else (0., 2*np.pi)
                    eta, alpha = np.meshgrid(np.linspace(lo, hi, 129, endpoint=True),
                                             np.linspace(0., 2*np.pi, 129, endpoint=True), indexing="xy")
                    theta, zeta = obj._map_to_boozer(eta, alpha, obj.iota, obj.nfp, coeffs, 0)
                    tm, zm = obj._map_to_intermediate(eta, alpha, obj.iota, obj.nfp, coeffs, 0)
                    dt, dz = desc_mapping(form, kind, topology, eta, alpha, obj, coeffs, denv)
                    error = float(max(np.max(np.abs(theta-dt)), np.max(np.abs(zeta-dz))))
                    assert error < 1e-12, (form, kind, topology, amplitude, error)
                    b = obj._target_B(eta)
                    for value in [theta, zeta, tm, zm, b]:
                        assert np.isfinite(value).all()
                    # Every curve uses the raw mapped coordinates. No shifts, wrapping,
                    # rescaling, triangulation, or periodic replication is applied.
                    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1), layout="constrained")
                    for ax, xx, yy, title, xlabel, ylabel in [
                        (axes[0], eta, alpha, r"$(\eta,\alpha)$", r"$\eta$ [rad]", r"$\alpha$ [rad]"),
                        (axes[1], zm, tm, "Intermediate", r"$\tilde\zeta$ [rad]", r"$\tilde\theta$ [rad]"),
                        (axes[2], zeta, theta, "Raw Boozer", r"$\zeta_B$ [rad]", r"$\theta_B$ [rad]"),
                    ]:
                        im = ax.contour(xx, yy, b, levels=np.linspace(b.min(), b.max(), 29), cmap="turbo", linewidths=.8)
                        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
                        fig.colorbar(im, ax=ax, label=r"Demo $|B|/B_{ref}$", shrink=.83)
                    fig.suptitle(f"{form} | {kind} | {topology} | amplitude={amplitude:g} | NFP=3 | iota=0.7")
                    stem = f"{form.lower()}-{kind.lower()}-{topology.lower()}-{level}"
                    fig.savefig(HERE / "figures" / f"{stem}.png", dpi=135)
                    plt.close(fig)
                    np.savez_compressed(HERE / "data" / f"{stem}.npz", eta=eta, alpha=alpha,
                                        theta_mid=tm, zeta_mid=zm, theta_B=theta, zeta_B=zeta, B_demo=b)
                    rows.append(dict(id=stem, formulation=form, stell_type=kind, topology=topology,
                                     amplitude=amplitude, NFP=3, iota=.7, xpoint=obj.xpoint,
                                     P_list=[-.6] if form=="OOPS" and kind=="pwO" else None,
                                     D_func="pi*(pi-x)/(pi-xpoint)" if obj.D_func else "pi-x",
                                     eta_range=[lo, hi], theta_B_range=[float(theta.min()),float(theta.max())],
                                     zeta_B_range=[float(zeta.min()),float(zeta.max())],
                                     max_desc_simsopt_abs_error=error,
                                     figure=f"figures/{stem}.png", data=f"data/{stem}.npz"))
    (HERE / "manifest.json").write_text(json.dumps({"schema":1, "kind":"target-only", "grid":[129,129],
        "endpoint":True, "python":platform.python_version(), "numpy":np.__version__,
        "matplotlib":matplotlib.__version__, "cases":rows}, ensure_ascii=False, indent=2)+"\n")
    with (HERE / "scan.csv").open("w", newline="") as out:
        fields = ["id", "formulation", "stell_type", "topology", "amplitude", "NFP", "iota", "xpoint", "max_desc_simsopt_abs_error"]
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"target_cases":len(rows), "max_mapping_difference":max(r["max_desc_simsopt_abs_error"] for r in rows)}))


if __name__ == "__main__":
    generate()
