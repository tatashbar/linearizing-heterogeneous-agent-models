"""Converts the outputs of grid_invertibility/tight_steady_state.py (w1j_tight_P0.npz and .json) into the
steady-state array file W1J_ss.npz read by grid_invertibility/jacobian_enclosure.py. The grids and the Tauchen
enclosure come from w1j_policy_P0.npz (through interval_tools.py). m_rad includes the 1e-12 m_hi enlargement for
E_pi e - 1 = -9.9e-14, as in the stored file.
By default the output goes to a temporary path and is compared with the stored W1J_ss.npz; the stored file is not
overwritten.

Run from the repository root:  python3 -I -B code/grid_invertibility/steady_state_arrays.py [OUT.npz]
Needs: numpy, scipy.  Run time: a few seconds.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'grid_invertibility'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/grid_invertibility/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os, sys, json, tempfile
import numpy as np

HERE = _DATA
from interval_tools import Ag, E, Plo, Pup, X, NA, nE, midrad, U

LAB = "CERTIFIED (outward rounding; arb for P, m); steady state from tight_steady_state.py"
CERT_MD5 = "0c426d60c2567e2a956acbd036c0c472"


def convert(tight_npz, tight_json, out_path):
    tt = np.load(tight_npz)
    js = json.load(open(tight_json))
    P_mid, P_rad = midrad(Plo, Pup)
    g_mid, g_rad = midrad(tt["g_lo"], tt["g_hi"])
    D_mid, D_rad = midrad(tt["D_lo"], tt["D_hi"])
    c_mid, c_rad = midrad(tt["c_lo"], tt["c_hi"])
    A_mid, A_rad = midrad(float(tt["A_lo"]), float(tt["A_hi"]))
    m_mid, m_rad = midrad(float(tt["m_lo_firm"]), float(tt["m_hi_firm"]))
    m_rad = U(m_rad + 1e-12 * float(tt["m_hi_firm"]))
    reach = np.zeros((NA, nE), bool)
    reach.ravel()[tt["reach"]] = True
    np.savez_compressed(
        out_path,
        a_nodes=Ag, e=E, P_mid=P_mid, P_rad=P_rad,
        g_mid=g_mid, g_rad=g_rad, D_mid=D_mid, D_rad=D_rad,
        m_mid=np.array([m_mid]), m_rad=np.array([m_rad]),
        A_ss_mid=np.array([A_mid]), A_ss_rad=np.array([A_rad]),
        lam_g_hi=js["lam_g"][1], lam_g_lo=js["lam_g"][0],
        delta_node_lo=js["delta_node_lo_all"], top_margin_lo=js["top_margin_lo"],
        constr_margin_lo=js["constr_margin_asset_lo_all"],
        cash_gap_lo=js["A_cash_gap_min"], cash_point_rad_hi=js["node_cash_prad_max"],
        theta1_hi=js["theta1_hi"], theta50_hi=js["theta50_hi"], theta100_hi=js["theta100_hi"],
        c_mid=c_mid, c_rad=c_rad, cash_nodes=X, v_lo=tt["vlo"], v_hi=tt["vhi"],
        reachable=reach, constrained=(tt["status_A"] == 1), label=LAB,
    )
    return out_path


def compare_keys(path_a, path_b):
    a, b = np.load(path_a), np.load(path_b)
    fa, fb = list(a.files), list(b.files)
    lines = []
    if fa != fb:
        lines.append(f"key lists differ: {fa} vs {fb}")
    for k in fa:
        if k not in fb:
            continue
        xa, xb = a[k], b[k]
        if xa.dtype != xb.dtype or xa.shape != xb.shape:
            lines.append(f"{k}: dtype/shape {xa.dtype}{xa.shape} vs {xb.dtype}{xb.shape}")
            continue
        if xa.dtype.kind in "UO":
            if str(xa) != str(xb):
                lines.append(f"{k}: {xa!r} vs {xb!r}")
        elif not np.array_equal(xa, xb):
            d = np.abs(xa.astype(np.float64) - xb.astype(np.float64))
            lines.append(f"{k}: not equal; max |Δ| = {d.max()!r} at {np.unravel_index(d.argmax(), d.shape)}")
    for k in fb:
        if k not in fa:
            lines.append(f"{k}: only in {path_b}")
    return lines


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        tempfile.gettempdir(), "W1J_ss_from_tight_check.npz")
    official = os.path.join(HERE, "W1J_ss.npz")
    if os.path.abspath(out) == os.path.abspath(official):
        sys.exit("refusing to overwrite the certified W1J_ss.npz; pass a temporary path")
    convert(os.path.join(HERE, "w1j_tight_P0.npz"),
            os.path.join(HERE, "w1j_tight_P0.json"), out)
    import hashlib
    def md5(p):
        return hashlib.md5(open(p, "rb").read()).hexdigest()
    got, want = md5(out), md5(official)
    print(f"wrote {os.path.basename(out)}" + (" (temporary folder)" if len(sys.argv) < 2 else ""))
    print(f"md5 {got}")
    print(f"certified W1J_ss.npz md5 {want} (expected {CERT_MD5})")
    if open(out, "rb").read() == open(official, "rb").read():
        print("BYTE-IDENTICAL to certified W1J_ss.npz")
    else:
        print("NOT byte-identical; key-by-key comparison (certified file was NOT overwritten):")
        for line in compare_keys(official, out) or ["(arrays match; zip/container bytes differ)"]:
            print("  " + line)
        sys.exit(1)
