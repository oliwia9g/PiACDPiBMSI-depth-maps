"""Wykresy i tabele do README na podstawie wyników kroków 01–08.

Wynik: results/figures/*.png, results/tables/*.csv, results/summary.md
Każdy wykres jest pomijany, jeśli brakuje danych wejściowych.
"""

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from depthmaps.cli import make_parser, setup
from depthmaps.correction import parse_corrected_name
from depthmaps.io import list_frames, load_gray, roi_slices
from depthmaps.sources import DepthSource

log = logging.getLogger("figures")

# Stała paleta (kolor należy do metody, nie do pozycji w rankingu)
MODEL_COLOR = {
    "sgbm": "#191919",
    "unidepth": "#257de0",
    "depth_anything": "#f47230",
    "metric3d": "#00b894",
    "depth_pro": "#6a4ce2",
    "gt": "#191919",
}
FIT_COLOR = {"raw": "#9c9c9c", "linear-image": "#257de0", "ransac-image": "#f47230",
             "huber-image": "#00b894", "linear-sequence": "#6a4ce2"}
LABEL = {"sgbm": "SGBM", "unidepth": "UniDepth", "unidepth_f": "UniDepth (znana f)",
         "depth_anything": "Depth Anything V2", "metric3d": "Metric3D", "depth_pro": "Depth Pro",
         "depth_pro_f": "Depth Pro (znana f)", "gt": "Ground truth"}
BASES = ["unidepth", "depth_anything", "metric3d", "depth_pro"]


def label(m: str) -> str:
    p = parse_corrected_name(m)
    if p:
        return f"{LABEL[p[0]]} + {p[1]} ({'zdjęcie' if p[2] == 'image' else 'sekwencja'})"
    return LABEL.get(m, m)


def base_of(m: str) -> str:
    p = parse_corrected_name(m)
    return (p[0] if p else m).removesuffix("_f")


def style_axes(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, cfg, name):
    out = cfg.results / "figures" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    log.info("-> %s", out)


# ----------------------------------------------------------------------------------------------
def fig_ecdf_raw(cfg, kind="clouds"):
    p = cfg.results / "tables" / f"ecdf_{kind}.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    prefix = "gt/" if kind == "meshes" else ""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for m in ["sgbm", *BASES, "unidepth_f", "depth_pro_f"]:
        col = prefix + m
        if col in df:
            ax.plot(df.error_m, df[col], lw=2, color=MODEL_COLOR[base_of(m)],
                    ls="--" if m.endswith("_f") else "-", label=label(m))
    ax.set(xlabel="błąd C2C [m]", ylabel="prawdopodobieństwo skumulowane",
           title=f"ECDF odległości do chmury GT — {'chmury punktów' if kind == 'clouds' else 'meshe TSDF'}, "
                 "bez korekcji", xlim=(0, df.error_m.max()), ylim=(0, 1))
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, cfg, f"ecdf_{kind}_raw.png")


def fig_ecdf_correction(cfg, kind="clouds"):
    p = cfg.results / "tables" / f"ecdf_{kind}.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    prefix = "gt/" if kind == "meshes" else ""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, base in zip(axes.flat, BASES):
        for variant, color in FIT_COLOR.items():
            col = prefix + (base if variant == "raw" else f"{base}+{variant}")
            if col in df:
                ax.plot(df.error_m, df[col], lw=2, color=color, ls="--" if variant == "raw" else "-",
                        label="bez korekcji" if variant == "raw" else variant.replace("-image", " / zdjęcie")
                        .replace("-sequence", " / sekwencja"))
        if prefix + "sgbm" in df:
            ax.plot(df.error_m, df[prefix + "sgbm"], lw=1.2, color="#191919", ls=":", label="SGBM (referencja)")
        ax.set_title(LABEL[base], fontsize=10)
        style_axes(ax)
    for ax in axes[1]:
        ax.set_xlabel("błąd C2C [m]")
    for ax in axes[:, 0]:
        ax.set_ylabel("prawdopodobieństwo skumulowane")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    axes[0, 0].set_ylim(0, 1)
    fig.suptitle(f"Wpływ korekcji MDE przez SGBM — {'chmury punktów' if kind == 'clouds' else 'meshe TSDF'}")
    fig.tight_layout()
    save(fig, cfg, f"ecdf_{kind}_correction.png")


def fig_metrics_bars(cfg):
    p = cfg.results / "tables" / "depth_metrics.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[(df["mask"] == "roi") & ~df.method.str.contains("ransac|huber")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.38 * len(df) + 1.5), sharey=True)
    df = df.sort_values("abs_rel", ascending=False)
    names = [label(m) for m in df.method]
    colors = [MODEL_COLOR[base_of(m)] for m in df.method]
    for ax, metric, title in [(axes[0], "abs_rel", "AbsRel (mniej = lepiej)"),
                              (axes[1], "delta1", "δ < 1.25 (więcej = lepiej)")]:
        ax.barh(names, df[metric], color=colors, height=0.7)
        for y, v in enumerate(df[metric]):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=7, color="#191919")
        ax.set_title(title, fontsize=10)
        style_axes(ax)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Metryki map głębi względem GT (piksele ROI, średnia po klatkach)")
    fig.tight_layout()
    save(fig, cfg, "depth_metrics.png")


def fig_error_by_distance(cfg):
    p = cfg.results / "tables" / "error_by_distance.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for m in ["sgbm"] + [f"{b}+linear-image" for b in BASES]:
        d = df[(df.method == m) & (df["count"] > 1000)]
        if len(d):
            ax.plot(d.bin_lo + 0.25, d.mae, lw=2, marker="o", ms=4, color=MODEL_COLOR[base_of(m)], label=label(m))
    ax.set(xlabel="odległość GT [m]", ylabel="MAE [m]", title="Błąd bezwzględny w funkcji odległości")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    save(fig, cfg, "error_by_distance.png")


def _show_map(ax, img, title, **kw):
    if img is None:
        ax.set_axis_off()
        return None
    im = ax.imshow(img, **kw)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def _row_labels(axes, labels):
    for ax, text in zip(axes[:, 0], labels):
        ax.text(-0.06, 0.5, text, transform=ax.transAxes, rotation=90, ha="right", va="center",
                fontsize=10, fontweight="bold", color="#333333")


def fig_qualitative(cfg, src, seq=None, idx=None):
    """Siatka 3x4: wiersz 1 — zdjęcie, GT, SGBM; wiersz 2 — sieci bez korekcji; wiersz 3 — po korekcji."""
    seq = seq or cfg.sequences[0]
    frames = list_frames(cfg, seq)
    if not frames:
        return
    f = frames[idx if idx is not None else len(frames) // 2]
    methods = ["gt", "sgbm", *BASES, *[f"{b}+linear-image" for b in BASES]]
    maps = {m: src.load(m, seq, f.stamp) for m in methods}
    maps = {m: d for m, d in maps.items() if d is not None}
    if len(maps) < 2:
        return
    r, c = roi_slices(cfg)
    gray = load_gray(f.left)[r, c]
    vmax = cfg["depth_range"]["max"]

    def crop(m):
        d = maps.get(m)
        return None if d is None else np.where(d[r, c] > 0, d[r, c], np.nan)

    kw = dict(cmap="viridis", vmin=0, vmax=vmax)
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.4), gridspec_kw=dict(wspace=0.04, hspace=0.16))
    _show_map(axes[0, 0], gray, "Zdjęcie lewe", cmap="gray")
    _show_map(axes[0, 1], crop("gt"), "Ground truth", **kw)
    im = _show_map(axes[0, 2], crop("sgbm"), "SGBM (białe = brak danych)", **kw)
    axes[0, 3].set_axis_off()
    for j, b in enumerate(BASES):
        im = _show_map(axes[1, j], crop(b), LABEL[b], **kw) or im
        _show_map(axes[2, j], crop(f"{b}+linear-image"), f"{LABEL[b]} + korekcja", **kw)
    _row_labels(axes, ["Referencja", "Sieci bez korekcji", "Po korekcji przez SGBM"])
    cax = axes[0, 3].inset_axes([0.12, 0.08, 0.08, 0.84])
    fig.colorbar(im, cax=cax, label="głębia [m]")
    fig.suptitle(f"Mapy głębi dla jednej klatki ({seq} / {f.stamp})", fontsize=11, y=0.95)
    save(fig, cfg, "qualitative_depth_maps.png")

    # mapy błędów względem GT, ten sam układ
    if "gt" in maps:
        gt = maps["gt"][r, c]

        def err(m):
            d = maps.get(m)
            if d is None:
                return None
            d = d[r, c]
            return np.where((d > 0) & (gt > 0), d - gt, np.nan)

        kw = dict(cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        fig, axes = plt.subplots(3, 4, figsize=(13, 8.4), gridspec_kw=dict(wspace=0.04, hspace=0.16))
        _show_map(axes[0, 0], gray, "Zdjęcie lewe", cmap="gray")
        im = _show_map(axes[0, 1], err("sgbm"), "SGBM", **kw)
        axes[0, 2].set_axis_off()
        axes[0, 3].set_axis_off()
        for j, b in enumerate(BASES):
            im = _show_map(axes[1, j], err(b), LABEL[b], **kw) or im
            _show_map(axes[2, j], err(f"{b}+linear-image"), f"{LABEL[b]} + korekcja", **kw)
        _row_labels(axes, ["Referencja", "Sieci bez korekcji", "Po korekcji przez SGBM"])
        cax = axes[0, 2].inset_axes([0.12, 0.08, 0.08, 0.84])
        fig.colorbar(im, cax=cax, label="głębia − GT [m]")
        axes[0, 3].text(0.0, 0.5, "czerwony = za daleko\nniebieski = za blisko\nbiały = dobrze",
                        transform=axes[0, 3].transAxes, va="center", fontsize=10, color="#333333")
        fig.suptitle(f"Błąd map głębi względem GT ({seq} / {f.stamp})", fontsize=11, y=0.95)
        save(fig, cfg, "qualitative_error_maps.png")


def fig_correction_scatter(cfg, src, seq=None):
    seq = seq or cfg.sequences[0]
    frames = list_frames(cfg, seq)
    if not frames:
        return
    f = frames[len(frames) // 2]
    ref = src.load("sgbm", seq, f.stamp)
    if ref is None:
        return
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    rng = np.random.default_rng(0)
    for ax, base in zip(axes, BASES):
        mde = src.load(base, seq, f.stamp)
        if mde is None:
            ax.axis("off")
            continue
        m = (ref > 0) & (mde > 0)
        x, y = mde[m], ref[m]
        idx = rng.choice(len(x), min(len(x), 30000), replace=False)
        ax.scatter(x[idx], y[idx], s=1, alpha=0.08, color="#9c9c9c", rasterized=True)
        xs = np.linspace(0, np.percentile(x, 99.5), 50)
        for kind in ["linear", "ransac", "huber"]:
            fit = src.correction(base, kind, "image", seq, f.stamp)
            if fit:
                ax.plot(xs, fit.slope * xs + fit.intercept, lw=2, color=FIT_COLOR[f"{kind}-image"],
                        label=f"{kind}: {fit.slope:.2f}·d + {fit.intercept:.2f}")
        ax.plot(xs, xs, lw=1, ls=":", color="#191919", label="y = x")
        ax.set(xlabel=f"głębia {LABEL[base]} [m]", ylabel="głębia SGBM [m]", title=LABEL[base])
        style_axes(ax)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(f"Dopasowanie korekcji liniowej, {seq} / {f.stamp}", fontsize=9)
    fig.tight_layout()
    save(fig, cfg, "correction_scatter.png")


# ----------------------------------------------------------------------------------------------
def runtime_table(cfg) -> pd.DataFrame | None:
    rows = []
    logs = cfg.output / "logs"
    for name in BASES:
        p = logs / f"mde_{name}.csv"
        if p.exists():
            d = pd.read_csv(p)
            row = dict(method=LABEL[name], frames=len(d), runtime_mean_s=d.runtime_s.mean(),
                       runtime_std_s=d.runtime_s.std())
            if d.focal_pred.notna().any():
                row |= dict(focal_pred_mean_px=d.focal_pred.mean(), focal_pred_std_px=d.focal_pred.std(),
                            focal_true_px=d.focal_true.iloc[0])
            rows.append(row)
    p = logs / "sgbm.csv"
    if p.exists():
        d = pd.read_csv(p)
        rows.append(dict(method="SGBM", frames=len(d), runtime_mean_s=d.runtime_s.mean(),
                         runtime_std_s=d.runtime_s.std(), valid_ratio_roi=d.valid_ratio_roi.mean()))
    if not rows:
        return None
    df = pd.DataFrame(rows).round(3)
    df.to_csv(cfg.results / "tables" / "runtime.csv", index=False)
    return df


def correction_table(cfg) -> pd.DataFrame | None:
    p = cfg.output / "correction" / "params.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype={"stamp": str})
    g = d.groupby(["method", "fit", "scope"]).agg(
        slope_mean=("slope", "mean"), slope_std=("slope", "std"), intercept_mean=("intercept", "mean"),
        intercept_std=("intercept", "std"), rmse_vs_sgbm_before=("rmse_before", "mean"),
        rmse_vs_sgbm_after=("rmse_after", "mean"), fits=("slope", "size")).reset_index().round(3)
    g.to_csv(cfg.results / "tables" / "correction_params.csv", index=False)
    return g


def write_summary(cfg, tables: dict[str, pd.DataFrame | None]):
    lines = ["# Podsumowanie wyników (generowane automatycznie przez scripts/09_figures.py)", ""]
    for title, df in tables.items():
        if df is None or df.empty:
            continue
        lines += [f"## {title}", "", df.to_markdown(index=False), ""]
    (cfg.results / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = make_parser(__doc__).parse_args()
    cfg = setup(args)
    (cfg.results / "tables").mkdir(parents=True, exist_ok=True)
    src = DepthSource(cfg)

    for kind in ("clouds", "meshes"):
        fig_ecdf_raw(cfg, kind)
        fig_ecdf_correction(cfg, kind)
    fig_metrics_bars(cfg)
    fig_error_by_distance(cfg)
    try:
        fig_correction_scatter(cfg, src)
    except FileNotFoundError as e:
        log.warning("Pomijam wykres korekcji: %s", e)
    try:
        fig_qualitative(cfg, src)
    except FileNotFoundError as e:
        log.warning("Pomijam wykres jakościowy: %s", e)

    def read(name):
        p = cfg.results / "tables" / name
        return pd.read_csv(p) if p.exists() else None

    c2c = read("c2c_clouds.csv")
    c2c_m = read("c2c_meshes.csv")
    dm = read("depth_metrics.csv")
    write_summary(cfg, {
        "Czas działania i ogniskowa": runtime_table(cfg),
        "Parametry korekcji": correction_table(cfg),
        "Metryki map głębi (ROI)": dm[dm["mask"] == "roi"] if dm is not None else None,
        "Metryki map głębi (tylko piksele SGBM)": dm[dm["mask"] == "sgbm"] if dm is not None else None,
        "C2C — chmury punktów (wszystkie sekwencje)": c2c[c2c.sequence == "ALL"] if c2c is not None else None,
        "C2C — meshe TSDF (wszystkie sekwencje)": c2c_m[c2c_m.sequence == "ALL"] if c2c_m is not None else None,
        "Trajektoria SLAM vs GT": read("trajectory_ate.csv"),
    })


if __name__ == "__main__":
    main()
