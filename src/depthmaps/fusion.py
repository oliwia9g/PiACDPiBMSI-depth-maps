"""Kamień 5: fuzja map głębi metodą TSDF (Truncated Signed Distance Function, open3d)."""

from __future__ import annotations

import numpy as np

from .geometry import Camera, invert_se3


class TsdfFusion:
    def __init__(self, cam: Camera, voxel_length: float = 0.02, sdf_trunc: float = 0.08,
                 depth_trunc: float = 7.0, min_depth: float = 0.4):
        import open3d as o3d

        self.o3d = o3d
        self.depth_trunc = depth_trunc
        self.min_depth = min_depth
        self.intrinsics = o3d.camera.PinholeCameraIntrinsic(cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy)
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.Gray32,
        )
        self.n_frames = 0

    def integrate(self, depth: np.ndarray, gray: np.ndarray, T_w_c: np.ndarray) -> None:
        o3d = self.o3d
        depth = depth.astype(np.float32).copy()
        depth[~np.isfinite(depth)] = 0.0
        depth[depth <= self.min_depth] = 0.0
        rgb = np.ascontiguousarray(np.repeat(gray[..., None], 3, axis=2))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color=o3d.geometry.Image(rgb),
            depth=o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=self.depth_trunc,
            convert_rgb_to_intensity=True,
        )
        # open3d oczekuje macierzy zewnętrznej świat -> kamera, czyli odwrotności T_w_c
        self.volume.integrate(rgbd, self.intrinsics, invert_se3(T_w_c))
        self.n_frames += 1

    def extract_mesh(self):
        mesh = self.volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        return mesh
