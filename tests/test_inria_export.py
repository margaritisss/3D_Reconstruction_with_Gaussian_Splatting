"""Small CPU-only checks for the DA3 to Graphdeco handoff."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial.transform import Rotation

from inria_3dgs import export_scene


class ExportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        poses = np.tile(np.eye(4)[:3], (2, 1, 1))
        poses[1, :, :3] = Rotation.from_euler('y', 30, degrees=True).as_matrix()
        poses[1, :, 3] = [1, 2, 3]
        self.prediction = SimpleNamespace(
            processed_images=np.arange(144, dtype='u1').reshape(2, 4, 6, 3),
            intrinsics=np.tile([[8., 0, 3], [0, 9, 2], [0, 0, 1]], (2, 1, 1)),
            extrinsics=poses,
        )
        self.xyz = np.arange(30).reshape(10, 3)

    def test_roundtrip(self):
        export_scene(self.prediction, self.xyz, self.xyz / 255, self.root, max_points=5)
        sparse = self.root / "sparse/0"
        lines = (sparse / "images.txt").read_text().splitlines()
        self.assertEqual(lines[1::2], ["", ""])
        fields = lines[2].split()
        rotation = Rotation.from_quat([float(fields[i]) for i in [2, 3, 4, 1]])
        pose = self.prediction.extrinsics[1]
        np.testing.assert_allclose(rotation.as_matrix(), pose[:, :3], atol=1e-7)
        np.testing.assert_allclose(np.array(fields[5:8], float), pose[:, 3])
        with Image.open(self.root / "images" / fields[-1]) as image:
            np.testing.assert_array_equal(image, self.prediction.processed_images[1])
        v = PlyData.read(sparse / 'points3D.ply')['vertex'].data
        self.assertEqual(len(v), 5)
        for coord, channel in zip("xyz", ("red", "green", "blue")):
            np.testing.assert_array_equal(v[coord], v[channel])
            np.testing.assert_array_equal(v["n" + coord], 0)

    def test_off_center_camera(self):
        self.prediction.intrinsics[0, 0, 2] += 2
        with self.assertRaisesRegex(ValueError, "centered"):
            export_scene(self.prediction, self.xyz, self.xyz / 255, self.root)
