"""Kamień 5: fuzja map głębi metodą TSDF (open3d ScalableTSDFVolume) -> mesh.

Dla każdej metody z tsdf.methods, każdego źródła pozycji z tsdf.poses i każdej sekwencji
integruje wszystkie dostępne mapy głębi i zapisuje mesh.

Wynik: outputs/meshes/<pozycje>/<metoda>/<sekwencja>.ply,  outputs/logs/tsdf.csv
"""

import csv
import logging
import time

from tqdm import tqdm

from depthmaps.cli import make_parser, setup
from depthmaps.fusion import TsdfFusion
from depthmaps.io import list_frames, load_camera, load_gray
from depthmaps.poses import get_poses
from depthmaps.sources import DepthSource

log = logging.getLogger("tsdf")


def main():
    p = make_parser(__doc__)
    p.add_argument("--methods", nargs="*", default=None)
    args = p.parse_args()
    cfg = setup(args)

    import open3d as o3d

    tc = cfg["tsdf"]
    cam = load_camera(cfg.path("camera"))
    src = DepthSource(cfg)
    methods = args.methods or tc["methods"]
    log_path = cfg.output / "logs" / "tsdf.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_log = not log_path.exists()

    with open(log_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["poses", "method", "sequence", "frames", "vertices", "triangles", "runtime_s"])
        for pose_kind in tc["poses"]:
            for seq in cfg.sequences:
                poses = get_poses(cfg, seq, pose_kind)
                frames = [f for f in list_frames(cfg, seq, limit=args.limit) if f.stamp in poses]
                for method in methods:
                    out = cfg.output / "meshes" / pose_kind / method / f"{seq}.ply"
                    if out.exists() and not args.overwrite:
                        continue
                    t0 = time.perf_counter()
                    fusion = TsdfFusion(cam, tc["voxel_length"], tc["sdf_trunc"], tc["depth_trunc"],
                                        cfg["depth_range"]["min"])
                    for f in tqdm(frames, desc=f"TSDF {method} {seq}", leave=False):
                        depth = src.load(method, seq, f.stamp)
                        if depth is not None:
                            fusion.integrate(depth, load_gray(f.left), poses[f.stamp])
                    if fusion.n_frames == 0:
                        log.warning("%s/%s: brak map głębi — pomijam", method, seq)
                        continue
                    mesh = fusion.extract_mesh()
                    out.parent.mkdir(parents=True, exist_ok=True)
                    o3d.io.write_triangle_mesh(str(out), mesh)
                    dt = time.perf_counter() - t0
                    w.writerow([pose_kind, method, seq, fusion.n_frames, len(mesh.vertices),
                                len(mesh.triangles), f"{dt:.1f}"])
                    fh.flush()
                    log.info("%s %s %s: %d klatek, %d wierzchołków (%.0f s)", pose_kind, method, seq,
                             fusion.n_frames, len(mesh.vertices), dt)


if __name__ == "__main__":
    main()
