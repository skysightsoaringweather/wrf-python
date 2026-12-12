"""Compare bounded kernels against the established public algorithms."""
from pathlib import Path
import unittest

import numpy as np
from wrf import (cape_3d, cape_3d_max, cape_cin_3d_max, interplevel, interplevel_uvw, omp_get_max_threads,
                 omp_set_num_threads)


class MemoryKernelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).parent / 'ci_tests/cape_reference.npz') as f:
            cls.inputs = [f[n] for n in ('p', 't', 'q', 'z', 'terrain', 'surface')]

    def setUp(self):
        self.threads = omp_get_max_threads()

    def tearDown(self):
        omp_set_num_threads(self.threads)

    def check_cape(self, fields, rows):
        cape, cin = (np.ma.asarray(a) for a in cape_3d(*fields, True, meta=False))
        expected = np.max(cape, axis=0)
        actual = cape_3d_max(*fields[:4], block_rows=rows)
        self.assertEqual(actual.dtype, expected.dtype)
        np.testing.assert_array_equal(actual.mask, expected.mask)
        np.testing.assert_array_equal(actual.data, expected.data)
        # CIN belongs to the parcel that sets the maximum; equal maxima resolve to the highest parcel.
        top_first = slice(None) if fields[0][0, 0, 0] < fields[0][-1, 0, 0] else slice(None, None, -1)
        level = np.ma.argmax(cape[top_first], axis=0)
        expected_cin = cin[top_first][(level, *np.indices(level.shape))]
        with_cin, actual_cin = cape_cin_3d_max(*fields[:4], block_rows=rows)
        np.testing.assert_array_equal(with_cin.mask, actual.mask)
        np.testing.assert_array_equal(with_cin.data, actual.data)
        self.assertEqual(actual_cin.dtype, expected_cin.dtype)
        np.testing.assert_array_equal(np.ma.getmaskarray(actual_cin), np.ma.getmaskarray(expected_cin))
        np.testing.assert_array_equal(actual_cin.filled(-1), expected_cin.filled(-1))
        return actual_cin

    def test_cape_real_columns_precision_order_strides_and_threads(self):
        for threads in (1, 4):
            omp_set_num_threads(threads)
            for dtype in (np.float32, np.float64):
                fields = [a.astype(dtype) for a in self.inputs]
                for rows in (1, 2, 16):
                    for reverse in (False, True):
                        with self.subTest(threads=threads, dtype=dtype, rows=rows, reverse=reverse):
                            view = [a[..., ::-1] for a in fields]
                            if reverse:
                                view[:4] = [a[::-1] for a in view[:4]]
                            cin = self.check_cape(view, rows)
                            # The fixture covers valid and missing (small-CAPE) inhibition.
                            self.assertTrue(np.ma.getmaskarray(cin).any())
                            self.assertFalse(np.ma.getmaskarray(cin).all())

    def test_cape_short_dry_saturated_low_pressure_columns(self):
        for n in (1, 2, 3, 20):
            for moisture in (0., .002, .025):
                p = np.broadcast_to(np.linspace(1000, 40, n)[:, None, None], (n, 3, 4)).copy()
                z = np.broadcast_to(np.linspace(100, 18000, n)[:, None, None], p.shape).copy()
                t = np.clip(300 - z*.006, 195, 310)
                q = np.full_like(p, moisture)
                self.check_cape([p, t, q, z, z[0], p[0]], 2)

    def test_cape_cin_capped_columns(self):
        # A moist mixed layer under a warm nose: the maximum-CAPE parcel has real inhibition.
        p = np.linspace(1000, 100, 40)
        z = 44330*(1 - (p/1013.25)**.1903)
        q = np.where(z < 1500, .014, .014*np.exp(-(z - 1500)/2500))
        for cap, minimum in ((0., None), (4., 5.), (6., 10.)):
            t = 303 - .0098*np.minimum(z, 1500) - .007*np.clip(z - 1500, 0, None)
            t = np.maximum(t + cap*np.exp(-((z - 1800)/400)**2), 210)
            for reverse in (False, True):
                with self.subTest(cap=cap, reverse=reverse):
                    fields = [np.broadcast_to(a[:, None, None], (p.size, 2, 3)).copy() for a in (p, t, q, z)]
                    if reverse:
                        fields = [a[::-1] for a in fields]
                    surface = slice(-1, None) if reverse else slice(0, 1)
                    cin = self.check_cape([*fields, fields[3][surface][0], fields[0][surface][0]], 2)
                    self.assertFalse(np.ma.getmaskarray(cin).any())
                    if minimum is not None:
                        self.assertTrue((cin > minimum).all())

    def test_cape_rejects_unsupported_inputs(self):
        fields = [a.astype(np.float32) for a in self.inputs[:4]]
        for rows in (0, -1):
            with self.assertRaises(ValueError): cape_3d_max(*fields, block_rows=rows)
        invalid = fields[0].copy(); invalid.flat[0] = np.nan
        with self.assertRaises(ValueError): cape_3d_max(invalid, *fields[1:])
        masked = np.ma.array(fields[0], mask=False)
        masked.mask.flat[0] = True
        with self.assertRaises(ValueError): cape_3d_max(masked, *fields[1:])
        with self.assertRaises(ValueError): cape_3d_max(fields[0][:-1], *fields[1:])
        with self.assertRaises(ValueError): cape_3d_max(*(a[0] for a in fields))
        with self.assertRaises(ValueError): cape_cin_3d_max(invalid, *fields[1:])
        with self.assertRaises(ValueError): cape_cin_3d_max(*fields, block_rows=0)

    def test_wind_preserves_brackets_missing_values_and_precision(self):
        rng = np.random.default_rng(22)
        base_z = np.array([100, 610, 1220, 1800, 2440, 4000, 8000], dtype=np.float64)
        levels = np.array([-50, 100, 610, 611, 1220, 2000, 2440, 8000, 9000], dtype=np.float32)
        for threads in (1, 4):
            omp_set_num_threads(threads)
            for dtype in (np.float32, np.float64):
                z = np.broadcast_to(base_z[:, None, None], (7, 5, 6)).astype(dtype).copy()
                z[:, 1, 2] += 325
                z[2:5, 2, 2] = [2000, 1300, 2500]  # Inversion: preserve top-down search.
                z[3, 3, 3] = z[2, 3, 3]  # Repeated heights.
                z[3, 4, 4] = np.nan
                fields = [rng.uniform(-150, 150, z.shape).astype(dtype) for _ in range(3)]
                fields[1][3, 0, 1] = np.nan
                for reverse in (False, True):
                    for rows in (1, 2, 16):
                        with self.subTest(threads=threads, dtype=dtype, reverse=reverse, rows=rows):
                            values = [a[::-1, :, ::-1] if reverse else a for a in (*fields, z)]
                            expected = [np.asarray(np.ma.filled(interplevel(a, values[3], levels, meta=False), np.nan), dtype=dtype)
                                        for a in values[:3]]
                            storage = [np.empty((len(levels), 10, 6), dtype=dtype) for _ in range(3)]
                            outputs = tuple(a[:, ::2] for a in storage)
                            actual = interplevel_uvw(*values, levels, out=outputs, block_rows=rows)
                            for result, ref, dest in zip(actual, expected, outputs):
                                self.assertIs(result, dest)
                                np.testing.assert_array_equal(result, ref)

    def test_exact_model_levels(self):
        heights = np.broadcast_to(np.array([4500., 5000., 5500.])[:, None, None], (3, 2, 3)).copy()
        wind = np.broadcast_to(np.array([0.25, 0.5, 0.75])[:, None, None], heights.shape).copy()
        # A missing neighbor must not contaminate a valid native sample.
        wind[2, 1, 1] = np.nan
        levels = [4499., 4500., 4999., 5000., 5001., 5500., 5501.]
        expected = np.broadcast_to(np.array([np.nan, 0.25, 0.4995, 0.5, 0.5005, 0.75, np.nan])[:, None, None],
                                   (len(levels), 2, 3)).copy()
        expected[4:6, 1, 1] = np.nan
        level_map = np.array([[4500., 5000., 5500.], [4499., 5000., 5501.]])
        expected_map = np.array([[0.25, 0.5, 0.75], [np.nan, 0.5, np.nan]])

        for order in (slice(None), slice(None, None, -1)):
            z, w = heights[order], wind[order]
            result = interplevel(w, z, levels, meta=False)
            np.testing.assert_allclose(np.ma.filled(result, np.nan), expected)
            result = interplevel(w, z, level_map, meta=False)
            np.testing.assert_equal(np.ma.filled(result, np.nan), expected_map)
            for scale, result in enumerate(interplevel_uvw(w, 2*w, 3*w, z, levels), start=1):
                np.testing.assert_allclose(result, scale * expected)

    def test_masked_heights_and_components(self):
        shape = (3, 3, 4)
        z = np.ma.array(np.broadcast_to(np.array([4500., 5000., 5500.])[:, None, None], shape),
                        mask=False)
        w = np.ma.array(np.broadcast_to(np.array([0., 17., 23.], dtype=np.float32)[:, None, None],
                                        shape), mask=False)
        # One row has only an exact sample, so it cannot establish vertical order.
        z.mask[[0, 2], 0, :] = True
        z.mask[1, 1, 0] = True
        w.mask[1, 1, 1] = True
        w.mask[0, 1, 2] = True
        levels = [4750., 5000.]
        exact = np.full(shape[1:], 17.)
        exact[1, 0] = np.nan
        exact[1, 1] = np.nan
        between = np.full(shape[1:], 8.5)
        between[0, :] = np.nan
        between[1, :3] = np.nan
        expected = np.stack((between, exact))
        # A second component is valid wherever the coordinates are valid.
        clean = expected.copy()
        clean[:, 1, 1] = [8.5, 17.]
        clean[0, 1, 2] = 8.5

        for order in (slice(None), slice(None, None, -1)):
            field, height = w[order], z[order]
            result = interplevel(field, height, levels, missing=-999., meta=False)
            np.testing.assert_array_equal(np.ma.getmaskarray(result), np.isnan(expected))
            np.testing.assert_equal(result.filled(np.nan), expected)
            targets = np.ma.array(np.full(shape[1:], 5000), mask=False)
            targets.mask[2, 3] = True
            expected_map = exact.copy()
            expected_map[2, 3] = np.nan
            result = interplevel(field, height, targets, missing=-999., meta=False)
            np.testing.assert_array_equal(np.ma.getmaskarray(result), np.isnan(expected_map))
            np.testing.assert_equal(result.filled(np.nan), expected_map)
            for rows in (1, 16):
                u, v, vertical = interplevel_uvw(field, field.data, field, height, levels,
                                                  block_rows=rows)
                np.testing.assert_equal(u, expected)
                np.testing.assert_equal(v, clean)
                np.testing.assert_equal(vertical, expected)

    def test_masked_integer_inputs_and_target_metadata(self):
        shape = (3, 2, 2)
        z = np.broadcast_to(np.array([4500., 5000., 5500.])[:, None, None], shape)
        w = np.ma.array(np.full(shape, 17, dtype=np.int16), mask=False)
        w.mask[1, 0, 0] = True
        for missing in (-999, np.nan, 1e30):
            result = interplevel(w, z, 5000, meta=False, missing=missing)
            self.assertEqual(result.dtype, w.dtype)
            np.testing.assert_array_equal(result.mask, [[True, False], [False, False]])
            self.assertEqual(result[0, 1], 17)
        targets = np.ma.array([[4750, 5000], [5000, 5500]], mask=[[True, False], [False, False]])
        from wrf import xarray_enabled
        if xarray_enabled():
            from xarray import DataArray
            result = interplevel(DataArray(w, dims=("z", "y", "x")), z, targets)
            self.assertTrue(np.isnan(result.values[0, 0]))
            self.assertTrue(np.isnan(result.coords["level"].values[0, 0]))
        with self.assertRaises(ValueError):
            interplevel_uvw(z, z, z, z, np.ma.array([5000., 5500.], mask=[False, True]))

    def test_direction_uses_the_widest_distinct_endpoints_across_blocks(self):
        shape = (6, 3, 2)
        height = np.broadcast_to(np.array([5750., 5500., 5250., 4750., 4500., 4250.])[:, None, None], shape)
        wind = (height - 5000.) / 125. + 3.
        for middle in ([5000., 5000.], [4800., 5100.]):
            for mask_outer_levels in (False, True):
                z = np.ma.array(height.copy(), mask=False)
                if mask_outer_levels:
                    z.mask[[0, -1], :, :] = True
                z.mask[:, 0, :] = True
                z.mask[2:4, 0, :] = False
                z.data[2:4, 0, :] = np.asarray(middle)[:, None]
                for order in (slice(None), slice(None, None, -1)):
                    h, w = z[order], wind[order]
                    for target in (5000., np.full(shape[1:], 5000.)):
                        result = interplevel(w, h, target, meta=False)
                        np.testing.assert_equal(result.filled(np.nan)[1:, :], 3.)
                    reference = interplevel(w, h, 5000., meta=False).filled(np.nan)
                    for rows in (1, 2, 16):
                        for result in interplevel_uvw(w, w, w, h, [5000.], block_rows=rows):
                            np.testing.assert_equal(result[0], reference)

    def test_integer_fill_uses_exact_equality(self):
        shape = (3, 2, 3)
        z = np.broadcast_to(np.array([4500., 5000., 5500.])[:, None, None], shape)
        plane = np.array([[199999, 200000, 200001], [200002, 199998, 17]], dtype=np.int32)
        field = np.ma.array(np.broadcast_to(plane, shape), mask=False)
        field.mask[1, 1, 2] = True
        expected_mask = np.array([[False, True, False], [False, False, True]])
        for target in (5000., np.full(shape[1:], 5000.)):
            result = interplevel(field, z, target, missing=200000, meta=False)
            self.assertEqual(result.dtype, plane.dtype)
            np.testing.assert_equal(np.ma.getmaskarray(result), expected_mask)
            np.testing.assert_equal(result.compressed(), plane[~expected_mask])

    def test_stacked_integer_products_keep_fractional_results(self):
        shape = (3, 2, 3)
        z = np.broadcast_to(np.array([4000., 6000., 7000.])[:, None, None], shape)
        first = np.broadcast_to(np.array([2, 3, 5], dtype=np.int16)[:, None, None], shape)
        fields = np.ma.array(np.stack((first, first + 3)), mask=False)
        fields.mask[0, 0, 0, 0] = True
        for target in (5000., np.full(shape[1:], 5000.)):
            result = interplevel(fields, z, target, missing=-999., meta=False)
            self.assertEqual(result.dtype, np.float64)
            self.assertTrue(result.mask[0, 0, 0])
            np.testing.assert_equal(result[:, 1, 2].filled(np.nan), [2.5, 5.5])
            self.assertEqual(result[1, 0, 0], 5.5)
        # Extra input times keep their existing integer output type.
        result = interplevel(fields[:, None], z[None], 5000., missing=-999., meta=False)
        self.assertEqual(result.dtype, fields.dtype)
        np.testing.assert_equal(result[:, 1, 2].filled(-999), [2, 5])

    def test_top_down_crossing_precedes_lower_exact_height(self):
        def grid(values):
            return np.broadcast_to(np.array(values)[:, None, None], (len(values), 2, 3)).copy()
        z, wind = grid([4500., 5000., 4600., 5400.]), grid([0., 17., 2., 4.])
        for target in (5000., np.full((2, 3), 5000.)):
            np.testing.assert_equal(interplevel(wind, z, target, meta=False), 3.)
            self.assertTrue(interplevel(wind[1:2], z[1:2], target, meta=False).mask.all())
        for result in interplevel_uvw(wind, wind, wind, z, [5000.]):
            np.testing.assert_equal(result, 3.)

    def test_wind_single_level_and_rejects_overlapping_outputs(self):
        z = np.ones((1, 2, 3), dtype=np.float32)
        outputs = interplevel_uvw(z, z, z, z, [0, 1, 2])
        self.assertTrue(all(np.isnan(a).all() for a in outputs))
        with self.assertRaises(ValueError): interplevel_uvw(z, z, z, z, [1], out=(z, z, z))
        with self.assertRaises(ValueError): interplevel_uvw(z, z, z, z, [])


if __name__ == '__main__': unittest.main()
