"""Ewaluacja A3: odległości chmura-chmura (C2C) do chmury ground truth + ECDF.

Oceniane są (1) scalone chmury punktów z 06_point_clouds.py oraz (2) meshe TSDF z 05_tsdf_fusion.py
(ich wierzchołki). Dla każdego punktu liczona jest odległość do najbliższego punktu chmury GT.

Wynik: results/tables/c2c_clouds.csv, results/tables/c2c_meshes.csv   (statystyki)
       results/tables/ecdf_clouds.csv, results/tables/ecdf_meshes.csv (krzywe ECDF)
       outputs/eval/c2c_colored/...ply  (chmury pokolorowane błędem — do podglądu w CloudCompare)
"""

import logging

import numpy as np
import pandas as pd

from depthmaps.cli import make_parser, setup
from depthmaps.evaluation.clouds import c2c_distances, distance_summary, ecdf, load_gt_cloud_cropped
from depthmaps.poses import get_poses

log = logging.getLogger("c2c")


def gt_cloud(cfg, o3d):
    ec = cfg["evaluation"]
    cache = cfg.output / "gt" / f"gt_crop_v{ec['gt_voxel']}.ply"
    if cache.exists():
        return o3d.io.read_point_cloud(str(cache))
    # Prostopadłościan: pozycje kamer wszystkich sekwencji ± (maks. głębia + margines)
    pos = np.vstack([np.array([T[:3, 3] for T in get_poses(cfg, s, "gt").values()]) for s in cfg.sequences])
    r = cfg["depth_range"]["max"] + ec["gt_crop_margin"]
    log.info("Wczytywanie i przycinanie chmury GT (jednorazowo, może potrwać kilka minut)...")
    pc = load_gt_cloud_cropped(cfg.path("gt_cloud"), pos.min(0) - r, pos.max(0) + r, ec["gt_voxel"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(cache), pc)
    log.info("Chmura GT: %d punktów -> %s", len(pc.points), cache)
    return pc


def colorize(pc, d, vmax, o3d):
    import matplotlib

    colors = matplotlib.colormaps["turbo"](np.clip(d / vmax, 0, 1))[:, :3]
    out = o3d.geometry.PointCloud(pc.points)
    out.colors = o3d.utility.Vector3dVector(colors)
    return out


def main():
    p = make_parser(__doc__)
    p.add_argument("--skip-meshes", action="store_true")
    args = p.parse_args()
    cfg = setup(args)

    import open3d as o3d

    ec = cfg["evaluation"]
    grid = np.round(np.arange(0, ec["c2c_max"] + 1e-9, 0.001), 3)
    gt = gt_cloud(cfg, o3d)

    targets = {"clouds": [(m, cfg.output / "clouds" / m) for m in ec["cloud_methods"]]}
    if not args.skip_meshes:
        targets["meshes"] = [(f"{pk}/{m}", cfg.output / "meshes" / pk / m)
                             for pk in cfg["tsdf"]["poses"] for m in cfg["tsdf"]["methods"]]

    for kind, items in targets.items():
        stats, curves = [], {"error_m": grid}
        for name, folder in items:
            all_d = []
            for seq in cfg.sequences:
                f = folder / f"{seq}.ply"
                if not f.exists():
                    continue
                if kind == "clouds":
                    pc = o3d.io.read_point_cloud(str(f))
                else:
                    mesh = o3d.io.read_triangle_mesh(str(f))
                    pc = o3d.geometry.PointCloud(mesh.vertices)
                d = c2c_distances(pc, gt)
                all_d.append(d)
                stats.append(dict(method=name, sequence=seq, **distance_summary(d)))
                col = cfg.output / "eval" / "c2c_colored" / kind / name / f"{seq}.ply"
                col.parent.mkdir(parents=True, exist_ok=True)
                o3d.io.write_point_cloud(str(col), colorize(pc, d, ec["c2c_max"], o3d))
            if all_d:
                d = np.concatenate(all_d)
                stats.append(dict(method=name, sequence="ALL", **distance_summary(d)))
                curves[name] = ecdf(d, grid)
                log.info("%-8s %-32s mediana = %.3f m, ≤5 cm = %.1f%%", kind, name, np.median(d),
                         100 * np.mean(d <= 0.05))
        tables = cfg.results / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(stats).round(4).to_csv(tables / f"c2c_{kind}.csv", index=False)
        pd.DataFrame(curves).round(4).to_csv(tables / f"ecdf_{kind}.csv", index=False)


if __name__ == "__main__":
    main()
