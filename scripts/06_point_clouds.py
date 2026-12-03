"""Ewaluacja A1 + A2: chmury punktów z map głębi i ich transformacja do układu ground truth.

A1: każda mapa głębi -> punkty w układzie kamery (X = x·d/f, Y = y·d/f, Z = d).
A2: punkty -> układ GT:  X_W = R·X_C + t  (T_w_c z pliku pozycji, kwaternion -> macierz obrotu).
Chmury wszystkich klatek sekwencji są łączone i przerzedzane wokselowo.

Wynik: outputs/clouds/<metoda>/<sekwencja>.ply  (układ GT)
       outputs/clouds_camera/<metoda>/<sekwencja>_<znacznik>.ply  (przykładowa klatka, układ kamery)
"""

import logging

import numpy as np
from tqdm import tqdm

from depthmaps.cli import make_parser, setup
from depthmaps.geometry import backproject, transform_points
from depthmaps.io import list_frames, load_camera, roi_mask
from depthmaps.poses import get_poses
from depthmaps.sources import DepthSource

log = logging.getLogger("clouds")


def main():
    p = make_parser(__doc__)
    p.add_argument("--methods", nargs="*", default=None)
    p.add_argument("--poses", default="gt")
    args = p.parse_args()
    cfg = setup(args)

    import open3d as o3d

    ec = cfg["evaluation"]
    cam = load_camera(cfg.path("camera"))
    src = DepthSource(cfg)
    lo, hi = cfg["depth_range"]["min"], cfg["depth_range"]["max"]

    for method in args.methods or ec["cloud_methods"]:
        for seq in cfg.sequences:
            out = cfg.output / "clouds" / method / f"{seq}.ply"
            if out.exists() and not args.overwrite:
                continue
            poses = get_poses(cfg, seq, args.poses)
            frames = [f for f in list_frames(cfg, seq, limit=args.limit) if f.stamp in poses]
            chunks, used = [], 0
            for i, f in enumerate(tqdm(frames, desc=f"{method} {seq}", leave=False)):
                depth = src.load(method, seq, f.stamp)
                if depth is None:
                    continue
                mask = roi_mask(cfg, depth.shape) & (depth >= lo) & (depth <= hi)
                pts_c, _, _ = backproject(depth, cam, step=ec["cloud_pixel_step"], mask=mask)
                if used == 0:  # A1: przykładowa chmura w układzie kamery
                    ex = cfg.output / "clouds_camera" / method / f"{seq}_{f.stamp}.ply"
                    ex.parent.mkdir(parents=True, exist_ok=True)
                    o3d.io.write_point_cloud(str(ex), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_c)))
                chunks.append(transform_points(poses[f.stamp], pts_c))  # A2
                used += 1
            if not chunks:
                log.warning("%s/%s: brak map głębi", method, seq)
                continue
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack(chunks)))
            pc = pc.voxel_down_sample(ec["cloud_voxel"])
            out.parent.mkdir(parents=True, exist_ok=True)
            o3d.io.write_point_cloud(str(out), pc)
            log.info("%s %s: %d klatek -> %d punktów", method, seq, used, len(pc.points))


if __name__ == "__main__":
    main()
