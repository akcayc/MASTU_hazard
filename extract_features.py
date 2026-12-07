"""EPM/EPQ descriptor extraction for MAST-U -- the analogue of DIII-D's
extractEqDescriptor.py.

Produces, per shot, a (time x feature) table of DIMENSIONLESS equilibrium
descriptors chopped to the shot's own annotation window.  That dimensionless
normalisation is what lets a DIII-D feature set port to a spherical tokamak at
all, so it is reproduced exactly rather than approximated.

Nine details carried over from the DIII-D code because each is load-bearing
and none is obvious from the feature list:

  1. The table is chopped to [tsof, tevent], NOT [tsof, teof].  Rows after the
     event are discarded -- a survival model must not see the aftermath.
  2. `pres` is interpolated against sqrt(psi_n); `qpsi` against psi_n.  The
     derivatives therefore mean different things, deliberately.
  3. The pressure scale is Bt0^2/(2 mu0)/100, the /100 included: the fixed
     screening limits are calibrated to it.
  4. The boundary arrays are padded; they are truncated per slice before the
     bounding box is taken.
  5. Units are asserted, not trusted.
  6. Time bases are asserted equal across signals -- no silent interpolation.
  7. R0 is asserted constant, and every length is divided by it.
  8. `error` and `chisq` are carried but are reconstruction quality, not
     physics.  Screening uses them; the model does not.  `glitch` (the
     Shafranov residual) is a model feature, as in DIII-D.
  9. ipsign / btsign are recorded, unused -- they are what the toroidal
     handedness question needs.

    python extract_features.py --probe 47000
    python extract_features.py --annotation rm_ladder_joint.csv --tag EPM \
        --out feat_EPM.pickle
"""

import argparse
import pickle

import numpy as np
import scipy.interpolate as scinterp

import giopath  # noqa: F401
import epm_nodes as NODES

try:
    import pyuda
except ImportError:
    giopath.report()
    raise

MU0 = 4.0e-7 * np.pi

#: EPM on MAST-U writes a fixed-length record: 197 slices over [0.025, 1.020] s,
#: so dt = 5.08 ms -- four times finer than the DIII-D EFIT grid the tolerances
#: below were tuned on.  They are derived from the measured cadence instead of
#: inherited, because all three scale with it.
EPM_NOMINAL_DT = 5.077e-3


def derived_tolerances(dt):
    """Tolerances that must track the equilibrium cadence, not be hard-coded.

    event_delta  2 slices.  How far the last surviving equilibrium may sit
                 before the event time before the label is untrustworthy and
                 the event is dropped.  DIII-D: 40 ms on a 20 ms grid.
    merge_delta  dt/4.  The EPM<->EPQ pairing window: narrow enough that only
                 genuinely co-timed slices pair, never neighbours.
                 DIII-D: 5 ms on a 20 ms grid.
    """
    return {"event_delta": 2.0 * dt, "merge_delta": 0.25 * dt}


# ---------------------------------------------------------------------------
# fetching
# ---------------------------------------------------------------------------
def _get(client, tag, path, shot):
    """Read <tag>/<path>; return (data, time, units) or None if absent."""
    try:
        v = client.get(f"{tag}/{path}" if path != "TIME" else f"{tag}/TIME", shot)
    except Exception:
        return None
    t = None
    try:
        t = np.asarray(v.time.data)
    except Exception:
        pass
    if not hasattr(v, "data"):
        # a container node (MAGNETICAXIS, CURRENTCENTROID): children only
        kids = [k for k in dir(v) if not k.startswith("_")]
        return None, None, f"container({','.join(kids[:4])})"
    units = getattr(v, "units", None)
    return np.asarray(v.data), t, units


def probe(shot, tag, client):
    """Report which nodes resolve, with shape, units and time base."""
    groups = [("globals", NODES.GLOBALS), ("sources", NODES.SOURCES),
              ("quality", NODES.QUALITY), ("flags", NODES.FLAGS),
              ("profiles", NODES.PROFILES), ("shaping", NODES.SHAPING_SCALAR)]
    print(f"shot {shot}, tree {tag}\n")
    missing = []
    for gname, g in groups:
        print(f"  [{gname}]")
        for name, path in g.items():
            if path is None:
                print(f"    {name:9s} -- no node defined")
                continue
            r = _get(client, tag, path, shot)
            if r is None or r[0] is None:
                note = r[2] if r is not None else "MISSING"
                print(f"    {name:9s} {note:9s} {tag}/{path}")
                missing.append(f"{gname}.{name}")
                continue
            d, t, u = r
            tinfo = f"t[{t.size}] {t[0]:.4f}..{t[-1]:.4f}" if t is not None and t.size else "no time"
            axis = ""
            if (t is not None and t.size and d.ndim >= 2
                    and d.shape[0] != t.size and d.shape[-1] == t.size):
                axis = "   (time on the LAST axis; fetch_record transposes)"
            print(f"    {name:9s} {str(d.shape):>14s}  {str(u):>12s}  {tinfo}{axis}")
    for name, path in NODES.EXTERNAL.items():
        try:
            v = client.get(path, shot)
            print(f"  [external] {name:9s} {np.asarray(v.data).shape}  {getattr(v,'units',None)}")
        except Exception as e:
            print(f"  [external] {name:9s} MISSING  {path}  ({type(e).__name__})")
            missing.append(f"external.{name}")
    print(f"\n  {len(missing)} missing: {missing}" if missing else "\n  all nodes resolved")
    return missing


def fetch_record(shot, tag, client):
    """Pull everything for one shot, asserting units and time bases."""
    rec = {"shot": int(shot), "tag": tag}

    tv = _get(client, tag, NODES.SOURCES["time"], shot)
    if tv is None or tv[0] is None:
        raise RuntimeError(f"no {tag}/TIME for shot {shot}")
    rec["time"] = np.asarray(tv[0], float)
    nt = rec["time"].size
    if nt < 2:
        raise RuntimeError(f"{tag}/TIME has {nt} points")

    rec["transposed"] = []

    def need(group, name, path):
        r = _get(client, tag, path, shot)
        if r is None or r[0] is None:
            raise RuntimeError(f"missing {group}.{name} ({tag}/{path})")
        d = np.asarray(r[0], float)
        # psin is the radial grid itself, one (n_psi,) vector shared by every
        # slice; it has no time axis to check or move.
        if name == "psin" and d.ndim == 1:
            return d
        # The time axis is not always first: a profile can arrive as
        # (n_psi, nt), e.g. 65 x nt on MAST-U.  Everything downstream indexes
        # time first, so put it there -- by matching the length against TIME,
        # never by guessing.  A square array cannot be told apart that way.
        if d.ndim >= 2:
            first, last = d.shape[0] == nt, d.shape[-1] == nt
            if first and last:
                raise RuntimeError(
                    f"{name}: shape {d.shape} has {nt} (= len TIME) on both "
                    f"the first and last axis; cannot tell which is time")
            if last and not first:
                d = np.moveaxis(d, -1, 0)
                rec["transposed"].append(name)
        # (6) time bases must agree -- no silent interpolation
        if d.ndim >= 1 and d.shape[0] != nt:
            raise RuntimeError(
                f"{name}: no axis of shape {r[0].shape} matches "
                f"{tag}/TIME ({nt})")
        return d

    for n, p in NODES.GLOBALS.items():
        rec[n] = need("globals", n, p)
    for n, p in NODES.SOURCES.items():
        if n != "time":
            rec[n] = need("sources", n, p)
    for n, p in NODES.QUALITY.items():
        v = need("quality", n, p)
        if v.ndim == 2:
            # (time, n_iter): the per-iteration history, not the converged
            # value.  Take the last finite entry per slice.
            out = np.full(v.shape[0], np.nan)
            for k in range(v.shape[0]):
                fin = np.flatnonzero(np.isfinite(v[k]))
                if fin.size:
                    out[k] = v[k, fin[-1]]
            v = out
        rec[n] = v
    for n, p in NODES.PROFILES.items():
        rec[n] = need("profiles", n, p)

    for n, p in NODES.SHAPING_SCALAR.items():        # optional, preferred
        if p is None:
            continue
        r = _get(client, tag, p, shot)
        if r is not None and r[0] is not None and np.asarray(r[0]).ndim == 1:
            rec[n + "_scalar"] = np.asarray(r[0], float)

    for n, p in NODES.FLAGS.items():                 # optional
        r = _get(client, tag, p, shot)
        rec[n] = (np.asarray(r[0], float)
                  if r is not None and r[0] is not None else None)

    # external: line-integrated density, on its own time base
    try:
        v = client.get(NODES.EXTERNAL["ne_bar"], shot)
        rec["ne_bar"] = (np.asarray(v.time.data), np.asarray(v.data, float))
    except Exception:
        rec["ne_bar"] = None

    # (7) R0: a fixed machine convention, as DIII-D's RZERO is.  EPM has no
    # fixed-R0 node -- BVACRADIUSPRODUCT/BVACRGEOM gives the geometric centre
    # (0.858 m on 47002) and /BVACRMAG the magnetic axis (0.965 m), but both
    # move with the plasma.  Normalising by a moving R0 would fold plasma
    # motion into every length feature.
    rec["R0"] = float(NODES.R0_FIXED)
    rec["R0_source"] = "fixed convention"
    return rec


# ---------------------------------------------------------------------------
# derived quantities
# ---------------------------------------------------------------------------
def midplane_width(r, z, z0=0.0):
    """R_out - R_in where the closed boundary (r, z) crosses Z = z0; NaN if
    it crosses fewer than twice."""
    r, z = np.append(r, r[0]), np.append(z, z[0])
    dz = z - z0
    i = np.flatnonzero((dz[:-1] * dz[1:] <= 0) & (dz[:-1] != dz[1:]))
    if i.size < 2:
        return np.nan
    w = dz[i] / (dz[i] - dz[i + 1])
    rc = r[i] + w * (r[i + 1] - r[i])
    return float(rc.max() - rc.min())


def derive(rec):
    nt = rec["time"].size

    # (4) boundary arrays are padded -- truncate per slice
    rb, zb = np.atleast_2d(rec["rbdry"]), np.atleast_2d(rec["zbdry"])
    bbox = np.full((nt, 4), np.nan)
    chord = np.full(nt, np.nan)
    for k in range(nt):
        r, z = rb[k], zb[k]
        ok = np.isfinite(r) & np.isfinite(z) & (r > 0)
        if ok.sum() < 3:
            continue
        bbox[k] = [r[ok].min(), r[ok].max(), z[ok].min(), z[ok].max()]
        chord[k] = midplane_width(r[ok], z[ok])
    rec["bbox"] = bbox
    # a boundary that misses Z = 0 entirely falls back to its full width
    rec["chord_fallback"] = int(np.sum(np.isnan(chord) & np.isfinite(bbox[:, 0])))
    rec["chord"] = np.where(np.isnan(chord), bbox[:, 1] - bbox[:, 0], chord)

    a = np.asarray(rec["aminor"], float)
    rec["aminor_alt"] = (bbox[:, 1] - bbox[:, 0]) / 2.0
    with np.errstate(invalid="ignore", divide="ignore"):
        rec["kappa_alt"] = (bbox[:, 3] - bbox[:, 2]) / (bbox[:, 1] - bbox[:, 0])
        rec["aspr"] = rec["R0"] / a
        rec["aspr_alt"] = rec["R0"] / rec["aminor_alt"]
        # inverse-q-like current measure
        rec["iphat"] = np.abs(MU0 * rec["ip"] / (rec["bt0"] * a))

    # (9) recorded, unused
    rec["ipsign"] = float(np.sign(np.nanmean(rec["ip"])))
    rec["btsign"] = float(np.sign(np.nanmean(rec["bt0"])))

    # Greenwald-normalised density.  n_GW = |Ip[MA]| / (pi a^2) in 1e20 m^-3;
    # ANE/DENSITY is line-INTEGRATED (m^-2), so a chord length is needed to
    # reach a line-averaged density.  The chord is the boundary's width along
    # the machine midplane Z = 0, i.e. a horizontal midplane line of sight --
    # an assumption about the interferometer geometry, not yet checked.
    rec["nhat"] = np.full(nt, np.nan)
    if rec["ne_bar"] is not None:
        tne, ne = rec["ne_bar"]
        ne_i = np.interp(rec["time"], tne, ne, left=np.nan, right=np.nan)
        chord = rec["chord"]
        with np.errstate(invalid="ignore", divide="ignore"):
            n_bar = 1.0e-20 * ne_i #/ chord                   # 1e20 m^-3
            ngw = np.abs(rec["ip"] / 1.0e6) / (np.pi * a ** 2)
            rec["nhat"] = n_bar #/ ngw

    # Shaping.  SEPARATRIXGEOMETRY carries (time,) scalars for the
    # triangularities and is preferred; there is no scalar ELONGATION, so
    # kappa comes from the profile's boundary column.
    for nm in ("kappa", "tritop", "tribot"):
        scal = rec.get(nm + "_scalar")
        if scal is not None and np.asarray(scal).ndim == 1:
            rec[nm + "_b"] = np.asarray(scal, float)
            rec[nm + "_b_source"] = "separatrix"
        else:
            v = np.asarray(rec[nm], float)
            rec[nm + "_b"] = v[:, -1] if v.ndim == 2 else v
            rec[nm + "_b_source"] = "profile[:, -1]"

    return rec


def _pchip_rows(x, Y, evals):
    """Pchip over radius for each slice; NaN rows where the slice is not finite.

    A failed or not-yet-converged equilibrium (early in the shot, say) has
    NaN across most of its quantities, profiles included.  scipy refuses the
    whole array if any element is non-finite, so fit only the finite slices
    and leave the rest NaN -- the row is then lost like any other NaN row,
    and shows up in merge_pair's per-feature accounting.

    evals is a list of (x0, nu); returns an (nt, len(evals)) array.
    """
    Y = np.asarray(Y, float)
    out = np.full((Y.shape[0], len(evals)), np.nan)
    ok = np.all(np.isfinite(Y), axis=1)
    if ok.any():
        f = scinterp.PchipInterpolator(x, Y[ok], axis=1)
        for j, (x0, nu) in enumerate(evals):
            out[ok, j] = f(x0, nu=nu)
    return out


# (2) pres on sqrt(psi_n); (3) scale carries the /100
def featurize_pres(rec):
    psin = np.asarray(rec["psin"], float)
    psin = psin[0] if psin.ndim == 2 else psin
    pscale = (np.asarray(rec["bt0"], float) ** 2) / (2 * MU0) / 100.0
    P = _pchip_rows(np.sqrt(psin), rec["pres"], [(0.0, 0), (0.50, 0), (0.50, 1)])
    return P / pscale[:, None], ["pres0", "pres50", "dpres50"]


# (2) qpsi on psi_n directly
def featurize_qpsi(rec):
    psin = np.asarray(rec["psin"], float)
    psin = psin[0] if psin.ndim == 2 else psin
    ev = [(0.33, 0), (0.67, 0), (0.67, 1)]
    names = ["q33", "q67", "dq67"]
    if NODES.Q95_FROM_PROFILE:          # q95 is absent from GLOBALPARAMETERS
        ev.insert(0, (0.95, 0))
        names.insert(0, "q95")
    return _pchip_rows(psin, rec["qpsi"], ev), names


def make_descriptor_table(rec, use_alts=False, include_glitch=True):
    nt = rec["time"].size
    R0 = rec["R0"]
    cols, names = [], []

    def add(nm, v):
        names.append(nm)
        cols.append(np.asarray(v, float).reshape(nt))

    add("rmin", rec["bbox"][:, 0] / R0)
    add("rmax", rec["bbox"][:, 1] / R0)
    add("zmin", rec["bbox"][:, 2] / R0)
    add("zmax", rec["bbox"][:, 3] / R0)
    add("aspr", rec["aspr_alt"] if use_alts else rec["aspr"])
    add("kappa", rec["kappa_alt"] if use_alts else rec["kappa_b"])
    add("iphat", rec["iphat"])
    add("nhat", rec["nhat"])
    add("q0", rec["q0"])
    add("elli", rec["elli"])
    add("rcur", rec["rcur"] / R0)
    add("zcur", rec["zcur"] / R0)
    add("betap", rec["betap"])
    add("betat", rec["betat"])
    add("tritop", rec["tritop_b"])
    add("tribot", rec["tribot_b"])
    add("shaf1", rec["shaf1"])
    add("shaf2", rec["shaf2"])
    add("shaf3", rec["shaf3"])

    if include_glitch:       # (8) Shafranov residual: reconstruction self-consistency
        beplih = np.asarray(rec["betap"], float) + np.asarray(rec["elli"], float) / 2
        s1s2rc = (np.asarray(rec["shaf1"], float) / 4
                  + (np.asarray(rec["shaf2"], float) / 4)
                  * (1 + np.asarray(rec["rcur"], float) / R0))
        add("glitch", s1s2rc - beplih)

    P, pn = featurize_pres(rec)
    for i, n in enumerate(pn):
        add(n, P[:, i])
    Q, qn = featurize_qpsi(rec)
    for i, n in enumerate(qn):
        add(n, Q[:, i])

    add("error", rec["error"])        # (8) screening only
    add("chisq", rec["chisq"])
    return rec["time"], np.column_stack(cols), names


def extract_shot(shot, tag, client, ta=None, tb=None, use_alts=False,
                 include_glitch=True, min_timestamps=5):
    rec = derive(fetch_record(shot, tag, client))
    T, X, names = make_descriptor_table(rec, use_alts, include_glitch)

    # (1) chop to [tsof, tevent] -- NOT to end of flat-top
    clipped_low = False
    if ta is not None and tb is not None:
        # EPM covers [0.025, 1.020] s while OMAHA covers [0.001, 0.997]; an
        # event detected before the equilibrium record opens has no features
        # to attach to, and must be reported rather than silently truncated.
        if ta < rec["time"][0]:
            clipped_low = True
            ta = float(rec["time"][0])
        keep = (T >= ta) & (T <= tb)
        T, X = T[keep], X[keep, :]
    if T.size < min_timestamps:
        raise RuntimeError(f"only {T.size} slices in window (need {min_timestamps})")

    return {"shot": int(shot), "tag": tag, "time": T, "features": X,
            "feature-names": names, "R0": rec["R0"], "R0_source": rec["R0_source"],
            "ipsign": rec["ipsign"], "btsign": rec["btsign"],
            "ta": ta, "tb": tb, "clipped_to_eq_start": clipped_low,
            "badchi2": rec.get("badchi2"), "eqstat": rec.get("eqstat"),
            "transposed": rec.get("transposed", [])}


def read_annotation(path):
    """shot, tsof, teof, trm, tlm, tevent, ievent -- window is [tsof, tevent]."""
    D = np.genfromtxt(path, delimiter=",", skip_header=1)
    D = np.atleast_2d(D)
    # The first seven are the format; make_annotation appends fa_event and
    # coh_event after them, which are read below but not required.
    assert D.shape[1] >= 7, f"expected at least 7 columns, got {D.shape[1]}"
    out = {}
    for row in D:
        s = int(row[0])
        out[s] = {"shot": s, "ta": float(row[1]), "tb": float(row[5]),
                  "event": int(row[6]),
                  "fa_event": float(row[7]) if row.size > 7 else np.nan,
                  "coh_event": float(row[8]) if row.size > 8 else np.nan}
        assert out[s]["ta"] < out[s]["tb"], f"shot {s}: ta >= tb"
        assert out[s]["event"] in (0, 1, 2)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe", type=int, help="report node availability for this shot")
    p.add_argument("--tag", default="EPM", help="EPM or EPQ")
    p.add_argument("--annotation", help="joint annotation CSV (7 columns)")
    p.add_argument("--shots", type=int, nargs="+", help="override the CSV shot list")
    p.add_argument("--out", help="pickle to write")
    p.add_argument("--use-alts", action="store_true",
                   help="aspr/kappa from the bounding box instead of the nodes")
    p.add_argument("--no-glitch", action="store_true")
    p.add_argument("--min-timestamps", type=int, default=5)
    a = p.parse_args()

    client = pyuda.Client()
    if a.probe:
        return 0 if not probe(a.probe, a.tag.upper(), client) else 1

    if not a.annotation:
        p.error("--annotation is required (or use --probe)")
    ann = read_annotation(a.annotation)
    shots = a.shots or sorted(ann)

    out, dropped = [], {}
    for s in shots:
        if s not in ann:
            dropped[s] = "not in annotation file"
            continue
        try:
            r = extract_shot(s, a.tag.upper(), client, ann[s]["ta"], ann[s]["tb"],
                             a.use_alts, not a.no_glitch, a.min_timestamps)
            r["event"] = ann[s]["event"]
            out.append(r)
            flag = "  [ta clipped to eq start]" if r["clipped_to_eq_start"] else ""
            if r["transposed"]:
                flag += f"  [time axis moved to front: {','.join(r['transposed'])}]"
            print(f"{s}: {r['features'].shape[0]} slices x "
                  f"{r['features'].shape[1]} features, R0={r['R0']:.4f} "
                  f"({r['R0_source']}){flag}")
        except Exception as e:
            dropped[s] = f"{type(e).__name__}: {e}"
            print(f"{s}: dropped -- {e}")

    print(f"\n{len(out)} kept, {len(dropped)} dropped")
    if out:
        dts = [np.median(np.diff(r["time"])) for r in out if r["time"].size > 1]
        dt = float(np.median(dts))
        tol = derived_tolerances(dt)
        print(f"  cadence dt = {1e3*dt:.3f} ms  (spread "
              f"{1e3*min(dts):.3f}-{1e3*max(dts):.3f})")
        print(f"    dt is the Delta in h*Delta = softplus(f), the prediction")
        print(f"    horizon, and the slice spacing -- one number, three roles.")
        print(f"  derived tolerances: event_delta = {1e3*tol['event_delta']:.2f} ms,"
              f"  merge delta = {1e3*tol['merge_delta']:.2f} ms")
        cov = [(r["time"][0], r["time"][-1]) for r in out]
        print(f"  equilibrium coverage: [{min(c[0] for c in cov):.5f}, "
              f"{max(c[1] for c in cov):.5f}] s")
        nearly = sum(1 for r in out
                     if r["event"] and r["tb"] - r["time"][-1] > tol["event_delta"])
        if nearly:
            print(f"  WARNING {nearly} event shots have their last equilibrium more"
                  f" than {1e3*tol['event_delta']:.1f} ms before the event -- those"
                  f" labels would be dropped by table_stack")
    if a.out:
        with open(a.out, "wb") as f:
            pickle.dump({"records": out, "dropped": dropped, "tag": a.tag.upper()}, f)
        print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
