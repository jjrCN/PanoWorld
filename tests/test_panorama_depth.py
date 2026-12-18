import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from panoworld_lrm.inference import render_result_panos, save_masked_lrm_pano
from panoworld_lrm.metric_utils import export_results


def sphere_render(*radii, side=64):
    """The surface of a sphere centered on the camera has constant radial depth."""
    y, x = np.mgrid[:side, :side] + 0.5 - side / 2
    z_cos = (side / 2) / np.sqrt(x**2 + y**2 + (side / 2)**2)
    z = np.repeat(np.asarray(radii)[:, None, None] * z_cos, 6, axis=0)
    return SimpleNamespace(
        depth=torch.from_numpy(z).float()[None, :, None],
        render=torch.zeros(1, len(z), 3, side, side),
        input={
            "input_images": torch.zeros(1, 1),
            "input_depths": torch.zeros(1, 1),
            "input_target_scene_name": ["scene"],
            "input_view_names": ["-".join(map(str, range(len(radii))))],
        },
        target={},
        depth_dist=None,
    )


class PanoramaDepthTest(unittest.TestCase):
    def test_radial_distance_across_faces_and_seams(self):
        _, depths = render_result_panos(sphere_render(2.0, 3.0))
        self.assertEqual(len(depths), 2)
        for depth, radius in zip(depths, (2.0, 3.0)):
            self.assertEqual(depth.shape, (64, 128))
            np.testing.assert_allclose(depth, radius, atol=2e-6)

    def test_only_mask_pixels_more_than_ten_cm_behind_valid_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # 11 cm behind, 9 cm behind, in front, and missing reference depth.
            reference = np.repeat([[1890, 1910, 2400, 0]], 32, axis=1)
            reference = np.repeat(reference, 64, axis=0).astype(np.uint16)
            Image.fromarray(reference).save(root / "place_depth.png")
            (root / "place_depth_scale.txt").write_text("1000")
            save_masked_lrm_pano(sphere_render(2.0), root, root / "raw.png", root / "mask.png")
            with Image.open(root / "mask.png") as image:
                masked = np.asarray(image)
            self.assertTrue((masked[:, :32] == 255).all())
            self.assertTrue((masked[:, 32:] == 0).all())

    def test_export_uses_one_scale_for_all_radial_maps(self):
        with tempfile.TemporaryDirectory() as directory:
            export_results(sphere_render(4.0, 1.0), directory)
            root = Path(directory) / "scene" / "0-1"
            scale = float((root / "rendering_depth_scale.txt").read_text())
            for index, radius in enumerate((4.0, 1.0)):
                with Image.open(root / "target_rendering_depth" / f"{index}.png") as image:
                    np.testing.assert_allclose(np.asarray(image) / scale, radius, atol=2 / scale)


if __name__ == "__main__":
    unittest.main()
