"""Dodatek: porównanie trajektorii SLAM z ground truth.

Pozycje z poses.txt (SLAM) są w lokalnym układzie SLAM. Wyznaczamy jedną transformację SE(3)
(metoda Umeyamy, bez skali — SLAM stereo jest metryczny) przenoszącą je do układu GT,
liczymy błąd trajektorii ATE i zapisujemy wyrównane pozycje — używa ich fuzja TSDF
w wariancie ``slam_aligned`` (porównanie: jak jakość pozycji wpływa na mesh).

Wynik: outputs/poses/slam_aligned/<sekwencja>.npz, results/tables/trajectory_ate.csv,
       results/figures/trajectories.png
"""

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from depthmaps.cli import make_parser, setup
from depthmaps.geometry import umeyama
from depthmaps.io import load_gt_poses, load_slam_poses
from depthmaps.poses import aligned_slam_path, rotation_angle_deg, save_pose_dict

log = logging.getLogger("trajectory")


def main():
    args = make_parser(__doc__).parse_args()
    cfg = setup(args)
    rows = []
    fig, axes = plt.subplots(1, len(cfg.sequences), figsize=(4.5 * len(cfg.sequences), 4.5), squeeze=False)

    for ax, seq in zip(axes[0], cfg.sequences):
        slam, gt = load_slam_poses(cfg, seq), load_gt_poses(cfg, seq)
        stamps = sorted(set(slam) & set(gt))
        P_slam = np.array([slam[s][:3, 3] for s in stamps])
        P_gt = np.array([gt[s][:3, 3] for s in stamps])

        T_align, _ = umeyama(P_slam, P_gt, with_scale=False)
        _, scale = umeyama(P_slam, P_gt, with_scale=True)
        aligned = {s: T_align @ slam[s] for s in stamps}
        save_pose_dict(aligned_slam_path(cfg, seq), aligned)

        pos_err = np.linalg.norm(np.array([aligned[s][:3, 3] for s in stamps]) - P_gt, axis=1)
        rot_err = np.array([rotation_angle_deg(aligned[s][:3, :3].T @ gt[s][:3, :3]) for s in stamps])
        length = np.sum(np.linalg.norm(np.diff(P_gt, axis=0), axis=1))
        rows.append(dict(sequence=seq, frames=len(stamps), length_m=length,
                         ate_rmse_m=np.sqrt(np.mean(pos_err**2)), ate_max_m=pos_err.max(),
                         rot_err_mean_deg=rot_err.mean(), rot_err_max_deg=rot_err.max(), sim3_scale=scale))
        log.info("%s: ATE RMSE = %.3f m, rot = %.2f°, skala = %.4f", seq, rows[-1]["ate_rmse_m"],
                 rot_err.mean(), scale)

        P_al = np.array([aligned[s][:3, 3] for s in stamps])
        ax.plot(P_gt[:, 0], P_gt[:, 1], "-", lw=2, label="ground truth")
        ax.plot(P_al[:, 0], P_al[:, 1], "--", lw=1.5, label="SLAM (wyrównany)")
        ax.set_title(f"{seq}\nATE RMSE = {rows[-1]['ate_rmse_m'] * 100:.1f} cm", fontsize=9)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.axis("equal")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)

    (cfg.results / "tables").mkdir(parents=True, exist_ok=True)
    (cfg.results / "figures").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(cfg.results / "tables" / "trajectory_ate.csv", index=False)
    fig.tight_layout()
    fig.savefig(cfg.results / "figures" / "trajectories.png", dpi=130)


if __name__ == "__main__":
    main()
