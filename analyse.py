# -*- coding: utf-8 -*-
"""Analysis of the measurement-drift runs."""
import os
import csv
import json
import numpy as np
from collections import defaultdict

from charts import Canvas, _font

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

MON = ["ks_in", "psi_in", "pred_psi", "ppos", "range", "ra"]
MON_LABEL = {"ks_in": "Input KS", "psi_in": "Input PSI", "pred_psi": "Output PSI",
             "range": "Range check", "ra": "Rank agreement", "ppos": "Positive rate"}
MON_COLOR = {"ks_in": "#1F3A5F", "psi_in": "#4C7EA8", "pred_psi": "#C9A227",
             "ppos": "#3C7A9E", "range": "#7A7A7A", "ra": "#B3541E"}
MODELS = ["lr", "rff", "gnb", "dt", "rf"]
MODEL_LABEL = {"lr": "Logistic reg.", "rff": "RBF kernel LR", "gnb": "Gaussian NB",
               "dt": "Decision tree", "rf": "Random forest"}
MODEL_COLOR = {"lr": "#1F3A5F", "rff": "#8B5E9E", "gnb": "#2E7D5B",
               "dt": "#C9A227", "rf": "#B3541E"}
SCEN_LABEL = {
    ("unit_div", "top"): "rescale /10 (key)",
    ("unit_div", "random"): "rescale /10 (random)",
    ("unit_mul", "top"): "rescale x10 (key)",
    ("unit_mul", "random"): "rescale x10 (random)",
    ("systemic", "all"): "rescale /10 (all)",
    ("mirror", "top"): "coding reversed (key)",
    ("mirror", "random"): "coding reversed (random)",
    ("saturate", "top"): "instrument ceiling (key)",
    ("saturate", "random"): "instrument ceiling (random)",
    ("swap", "top_pair"): "two columns swapped",
    ("recode01", "top_bin"): "codes swapped (key)",
    ("recode01", "rand_bin"): "codes swapped (random)",
}
HARMLESS = ("offset_sd", "noise")
CASEMIX = ("prevalence",)


def load():
    rows = []
    with open(os.path.join(RES, "drift_runs.csv"), encoding="utf-8") as fh:
        num = ("auc_before", "auc_after", "delta_auc", "acc_before", "acc_after", "delta_acc",
               "brier_before", "brier_after", "ks_in", "psi_in", "range", "ra", "pred_psi",
               "ppos", "imp_value", "imp_rank", "thr_ks_in", "thr_psi_in", "thr_range", "thr_ra",
               "thr_pred_psi", "thr_ppos")
        for r in csv.DictReader(fh):
            for k in num:
                v = r.get(k, "")
                r[k] = float(v) if v not in ("", None) else np.nan
            r["rep"] = int(r["rep"])
            r["seed"] = int(r["seed"])
            r["imp_rank"] = int(r["imp_rank"]) if r.get("imp_rank") not in ("", None) else 0
            rows.append(r)
    return rows


def det(rows, mon):
    vals = [1.0 if (np.isfinite(r["thr_" + mon]) and np.isfinite(r[mon]) and r[mon] > r["thr_" + mon])
            else 0.0 for r in rows]
    return float(np.mean(vals)) if vals else np.nan


# ---------------------------------------------------------------- figures
def hbars(path, labels, values, colors, xlim, xlab, title, w=900, h=None, fmt="{:.3f}",
          annotate=None):
    h = h or (90 + 34 * len(labels))
    cv = Canvas(w, h, margin=(178, 58, 128, 58))
    n = len(labels)
    cv.axes(xlim, (0, n), [], [], xlab, "", xfmt=fmt, title=title)
    l, t, r, b = cv.box
    slot = (b - t) / n
    zero = cv.X(0, xlim)
    cv.d.line([zero, t, zero, b], fill="black", width=2 * 3)
    for i, (lab, v, col) in enumerate(zip(labels, values, colors)):
        cy = t + slot * (i + 0.5)
        x = cv.X(v, xlim)
        cv.d.rectangle([min(zero, x), cy - slot * 0.32, max(zero, x), cy + slot * 0.32], fill=col)
        cv.d.text((l - 8 * 3, cy), lab, font=_font(9 * 3), fill="black", anchor="rm")
        if annotate:
            cv.d.text((max(zero, x) + 6 * 3, cy), annotate[i], font=_font(9 * 3),
                      fill=(0x44, 0x44, 0x44), anchor="lm")
    cv.finish(path, w, h)


def grouped(path, labels, series, ylim, yticks, ylab, title, w=1050, h=540, fmt="{:.2f}"):
    cv = Canvas(w, h, margin=(80, 66, 40, 118))
    n_g, n_s = len(labels), len(series)
    cv.axes((0, n_g), ylim, [], yticks, "", ylab, yfmt=fmt, title=title)
    l, t, r, b = cv.box
    slot = (r - l) / n_g
    bw = slot / (n_s + 1.4)
    base = cv.Y(0, ylim)
    for k, (nm, vals, col) in enumerate(series):
        for i, v in enumerate(vals):
            if not np.isfinite(v):
                continue
            left = l + slot * i + (slot - n_s * bw) / 2
            cx = left + bw * (k + 0.5)
            y = cv.Y(v, ylim)
            cv.d.rectangle([cx - bw * 0.42, min(y, base), cx + bw * 0.42, max(y, base)], fill=col)
    for i, lab in enumerate(labels):
        cv.d.text((l + slot * (i + 0.5), b + 10 * 3), lab, font=_font(8 * 3),
                  fill="black", anchor="mt")
    cv.legend([(nm, col, False) for nm, _, col in series], "tr")
    cv.finish(path, w, h)


def main():
    rows = load()
    harmful = [r for r in rows if r["op"] not in HARMLESS + CASEMIX]
    harmless = [r for r in rows if r["op"] in HARMLESS]
    casemix = [r for r in rows if r["op"] in CASEMIX]
    print(f"{len(rows)} runs | harmful {len(harmful)} | harmless change {len(harmless)} "
          f"| case-mix {len(casemix)}")

    by = defaultdict(list)
    for r in rows:
        by[(r["op"], r["mode"])].append(r)

    # ---------------- 1. damage
    scen = []
    for (op, mode), rs in by.items():
        if op in HARMLESS + CASEMIX:
            continue
        rec = dict(op=op, mode=mode, n=len(rs),
                   label=SCEN_LABEL.get((op, mode), f"{op}/{mode}"),
                   dauc=float(np.mean([x["delta_auc"] for x in rs])),
                   dacc=float(np.mean([x["delta_acc"] for x in rs])),
                   harm=float(np.mean([x["delta_auc"] > 0.05 for x in rs])))
        for m in MODELS:
            sub = [x for x in rs if x["model"] == m]
            if sub:
                rec[f"dauc_{m}"] = float(np.mean([x["delta_auc"] for x in sub]))
                rec[f"dacc_{m}"] = float(np.mean([x["delta_acc"] for x in sub]))
        scen.append(rec)
    scen.sort(key=lambda x: -x["dauc"])

    print("\n=== performance lost, by drift (mean over datasets, seeds, models) ===")
    print(f"{'drift':30s}{'dAUC':>8s}{'dACC':>8s}{'P(harm)':>9s}")
    for s in scen:
        print(f"{s['label']:30s}{s['dauc']:8.3f}{s['dacc']:8.3f}{s['harm']:9.2f}")

    # ---------------- 2. the blind spot
    blind = [r for r in rows if r["op"] == "systemic"]
    blind_tab = {}
    print("\n=== uniform rescaling of every continuous feature ===")
    for m in MODELS:
        sub = [r for r in blind if r["model"] == m]
        if not sub:
            continue
        blind_tab[m] = dict(dauc=float(np.mean([x["delta_auc"] for x in sub])),
                            dacc=float(np.mean([x["delta_acc"] for x in sub])),
                            dbr=float(np.mean([x["brier_after"] - x["brier_before"] for x in sub])))
        print(f"  {MODEL_LABEL[m]:18s} dAUC={blind_tab[m]['dauc']:+.3f} "
              f"dACC={blind_tab[m]['dacc']:+.3f} dBrier={blind_tab[m]['dbr']:+.3f}")

    # ---------------- 3. monitors
    mon_rows = []
    for (op, mode), rs in sorted(by.items()):
        if op in HARMLESS + CASEMIX:
            continue
        rec = dict(label=SCEN_LABEL.get((op, mode), f"{op}/{mode}"), op=op, mode=mode,
                   harm=float(np.mean([r["delta_auc"] > 0.05 for r in rs])))
        for mon in MON:
            rec[mon] = det(rs, mon)
        mon_rows.append(rec)
    mon_rows.sort(key=lambda x: -x["harm"])

    alarm_h = {mon: det(harmless, mon) for mon in MON}
    alarm_c = {mon: det(casemix, mon) for mon in MON}

    print("\n=== detection rate at a 5% sampling-noise threshold ===")
    print(f"{'drift':30s}" + "".join(f"{MON_LABEL[m]:>13s}" for m in MON) + f"{'P(harm)':>9s}")
    for rec in mon_rows:
        print(f"{rec['label']:30s}" + "".join(f"{rec[mon]:13.2f}" for mon in MON)
              + f"{rec['harm']:9.2f}")
    print(f"{'alarm on harmless change':30s}" + "".join(f"{alarm_h[m]:13.2f}" for m in MON))
    print(f"{'alarm on case-mix change':30s}" + "".join(f"{alarm_c[m]:13.2f}" for m in MON))

    # ---------------- 4. concentration by importance
    conc = {}
    for op, lab in [("unit_mul", "rescale x10"), ("unit_div", "rescale /10")]:
        for mode, key in [("top", "key feature"), ("random", "random feature")]:
            sub = [r for r in harmful if r["op"] == op and r["mode"] == mode]
            conc[f"{lab} | {key}"] = dict(
                n=len(sub),
                dauc=float(np.mean([x["delta_auc"] for x in sub])),
                harm=float(np.mean([x["delta_auc"] > 0.05 for x in sub])))
    print("\n=== targeting the important feature vs a random one ===")
    for k, v in conc.items():
        print(f"  {k:28s} n={v['n']:5d}  dAUC={v['dauc']:.3f}  P(harm)={v['harm']:.2f}")

    # ---------------- 5. model robustness
    rob = {}
    for m in MODELS:
        sub = [r for r in harmful if r["model"] == m]
        rob[m] = dict(dauc=float(np.mean([x["delta_auc"] for x in sub])),
                      dacc=float(np.mean([x["delta_acc"] for x in sub])),
                      harm=float(np.mean([x["delta_auc"] > 0.05 for x in sub])),
                      auc=float(np.mean([x["auc_before"] for x in sub])))
    print("\n=== mean damage by model ===")
    for m in MODELS:
        print(f"  {MODEL_LABEL[m]:18s} clean AUC={rob[m]['auc']:.3f} "
              f"dAUC={rob[m]['dauc']:.3f} dACC={rob[m]['dacc']:.3f} P(harm)={rob[m]['harm']:.2f}")

    # ---------------- 6. exact invariance check on all-continuous datasets
    allc = {"wdbc", "parkinsons", "bupa", "transfusion", "haberman"}
    inv = {}
    for m in MODELS:
        sub = [r for r in blind if r["model"] == m and r["dataset"] in allc]
        if sub:
            inv[m] = dict(n=len(sub),
                          dauc=float(np.mean([x["delta_auc"] for x in sub])),
                          dacc=float(np.mean([x["delta_acc"] for x in sub])))
    print("\n=== uniform rescaling, all-continuous datasets only ===")
    for m, v in inv.items():
        print(f"  {MODEL_LABEL[m]:18s} n={v['n']:4d} dAUC={v['dauc']:+.4f} dACC={v['dacc']:+.3f}")

    out = dict(n_runs=len(rows), scenarios=scen, blind_spot=blind_tab, monitors=mon_rows,
               alarm_harmless=alarm_h, alarm_casemix=alarm_c, concentration=conc,
               robustness=rob, invariance=inv)
    with open(os.path.join(RES, "analysis.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    draw(scen, mon_rows, alarm_h, alarm_c, rows, conc, blind)
    print("\nfigures written")


def draw(scen, mon_rows, alarm_h, alarm_c, rows, conc, blind):
    # Fig 1: damage ranking
    s = sorted(scen, key=lambda x: -x["dauc"])
    hbars(os.path.join(FIG, "fig1_damage.png"),
          [x["label"] for x in s], [x["dauc"] for x in s],
          ["#B3541E" if x["dauc"] > 0.1 else "#7A9AB5" for x in s],
          (0, max(0.35, max(x["dauc"] for x in s) * 1.25)),
          "Loss in AUC",
          "How much discrimination each measurement drift destroys",
          w=980,
          annotate=[f"{x['dacc']:+.2f} acc" for x in s])

    # Fig 2: blind spot
    cv = Canvas(720, 520)
    cv.axes((0, 0.46), (0, 0.44), [0, 0.1, 0.2, 0.3, 0.4], [0, 0.1, 0.2, 0.3, 0.4],
            "Loss in AUC", "Loss in accuracy at 0.5", yfmt="{:.1f}", xfmt="{:.1f}",
            title="Uniform unit conversion: AUC says fine, the classifier is dead")
    cv.d.line([cv.X(0, (0, 0.46)), cv.Y(0, (0, 0.44)), cv.X(0.46, (0, 0.46)),
               cv.Y(0, (0, 0.44))], fill=(215, 215, 215), width=1)
    for m in MODELS:
        sub = [r for r in blind if r["model"] == m]
        if not sub:
            continue
        cv.markers([min(0.455, max(0.0, x["delta_auc"])) for x in sub],
                   [min(0.435, max(0.0, x["delta_acc"])) for x in sub],
                   (0, 0.46), (0, 0.44), MODEL_COLOR[m], r=3)
    cv.legend([(MODEL_LABEL[m], MODEL_COLOR[m], False) for m in MODELS], "tr")
    cv.finish(os.path.join(FIG, "fig2_blind_spot.png"), 720, 520)

    # Fig 3: monitor detection
    labels = [x["label"] for x in mon_rows]
    series = [(MON_LABEL[m], [x[m] for x in mon_rows], MON_COLOR[m]) for m in MON]
    grouped(os.path.join(FIG, "fig3_monitors.png"), labels, series,
            (0, 1.0), [0, 0.25, 0.5, 0.75, 1.0], "Detection rate",
            "Which monitor catches which drift", w=1250, h=560)

    # Fig 4: alarm rates
    labels4 = ["harmless shift", "case-mix change"]
    series4 = [(MON_LABEL[m], [alarm_h[m], alarm_c[m]], MON_COLOR[m]) for m in MON]
    grouped(os.path.join(FIG, "fig4_alarms.png"), labels4, series4,
            (0, 1.0), [0, 0.25, 0.5, 0.75, 1.0], "Alarm rate",
            "Alarms raised on changes that do no harm", w=900, h=520)

    # Fig 5: targeted vs random
    keys = ["rescale x10", "rescale /10"]
    series5 = [
        ("key feature", [conc[f"{k} | key feature"]["dauc"] for k in keys], "#B3541E"),
        ("random feature", [conc[f"{k} | random feature"]["dauc"] for k in keys], "#7A9AB5"),
    ]
    grouped(os.path.join(FIG, "fig5_targeting.png"), keys, series5,
            (0, 0.30), [0, 0.1, 0.2, 0.3], "Loss in AUC",
            "Drifting the feature the model relies on costs twice as much", w=760, h=480)


if __name__ == "__main__":
    main()
