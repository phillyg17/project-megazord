from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare import classify, measure, metrics, scan, WIDTH, LAYERS
from checkpoints import check
from patches import digest, swap


class Tests(unittest.TestCase):
    def test_patch_round_trip(self):
        x = np.array([0x0000, 0x3f80, 0xbf80], dtype="<u2")
        y = np.array([0x8000, 0x3f80, 0x4020], dtype="<u2")
        mask = x ^ y
        before, after = digest(x), digest(y)
        result = swap(x, mask, before, after)
        self.assertEqual(digest(x), before)
        np.testing.assert_array_equal(result, y)
        np.testing.assert_array_equal(swap(result, mask, after, before), x)

    def test_patch_rejects_wrong_input_and_damage(self):
        x, y = np.array([[1, 2], [2, 3]], dtype="<u2")
        mask = x ^ y
        for source, change in [(y, mask), (x, mask ^ 1), (x, mask[:1]), (x.astype(float), mask)]:
            with self.assertRaises(ValueError):
                swap(source, change, digest(x), digest(y))

    def test_counts_and_alignment(self):
        a = np.array([1,2,3,4,5],dtype=np.float32)
        b = np.array([1,3,4,5,5],dtype=np.float32)
        c = np.array([1,2,6,3,8],dtype=np.float32)
        r = metrics(measure(a,b,c))
        self.assertEqual([r[k] for k in ("n","g_changed","n_changed","both_changed","same_direction","reverted")],
                         [5,3,4,3,1,1])
        self.assertEqual((r["g2"], r["n2"], r["dot"]), (3,18,-1))
        self.assertAlmostEqual(r["delta_cosine"], -1/np.sqrt(54))
        self.assertAlmostEqual(r["n_relative_l2"], np.sqrt(18/76))

    def test_zero_norms(self):
        z = np.zeros(8)
        r = metrics(measure(z,z,z))
        for key in ("n_relative_l2","delta_cosine","direction_agreement","n_parallel_fraction"):
            self.assertIsNone(r[key])

    def test_refuse_nonfinite(self):
        with self.assertRaises(ValueError):
            measure(np.ones(2), np.array([np.inf, 1]), np.ones(2))

    def test_packed_table(self):
        a = np.ones((4,LAYERS*WIDTH), dtype=np.float32)
        b = a.copy()
        b[:,2*WIDTH:3*WIDTH] += 1
        slices = measure(a,b,a,True)
        np.testing.assert_allclose(slices.sum(axis=0), measure(a,b,a))
        self.assertEqual(metrics(slices[2])["reverted"], WIDTH*4)
        self.assertEqual(metrics(slices[3])["reverted"], 0)

    def test_shared_boundary(self):
        cfg = {"num_hidden_layers":42,"num_kv_shared_layers":18,"layer_types":["example"]*42}
        name = "model.language_model.layers.{}.self_attn.{}_proj.weight"
        self.assertEqual(classify(name.format(23,"k"),cfg)[0],"self_attn.k_proj")
        self.assertEqual(classify(name.format(24,"v"),cfg)[0],"unused_kv")
        self.assertEqual(classify(name.format(41,"o"),cfg)[0],"self_attn.o_proj")

    def test_positioned_reads(self):
        with tempfile.TemporaryFile() as f:
            data = np.array([0,1,2,-2,1,1,2,-2,-1,1,2,3],dtype=np.float32)
            f.write((data.view(np.uint32)>>16).astype("<u2").tobytes())
            f.flush()
            parts = [(f,i,(4,)) for i in (0,8,16)]
            np.testing.assert_allclose(scan(parts,False),measure(*data.reshape(3,4)))
            self.assertEqual(metrics(scan([parts[0]]*3,False))["g_changed"],0)
            with self.assertRaises(ValueError):
                scan([(f,0,(4,)),(f,8,(2,2)),(f,16,(4,))],False)

    def test_digest(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"test"
            path.write_bytes(b"abc")
            check(path, {"bytes":3, "sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"})
            path.write_bytes(b"def")
            with self.assertRaises(ValueError):
                check(path, {"bytes":3, "sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"})
