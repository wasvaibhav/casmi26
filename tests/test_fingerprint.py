"""Run: python -m tests.test_fingerprint"""
import numpy as np

from casmi.fingerprint import fingerprint_bits, meta_row, top_peaks


def test_top_peaks_drops_above_precursor_and_pads():
    p = top_peaks([50.0, 100.0, 150.0, 400.0], [0.2, 1.0, 0.5, 0.9], precursor_mz=200.0, n=4)
    assert p.shape == (4, 2)
    assert list(p[:3, 0]) == [100.0, 150.0, 50.0] and p[3].tolist() == [0.0, 0.0]  # 400 dropped, padded
    assert p[0, 1] == 1.0


def test_meta_and_bits():
    m = meta_row(500.0, [20.0, 40.0], True, "[M+Na]+")
    assert m[0] == 0.5 and abs(m[1] - 0.3) < 1e-6 and m[2] == 1 and m[3:].sum() == 1
    assert meta_row(500.0, None, False, "[M-H]-")[1] == 0
    b = fingerprint_bits("CCO")
    assert b.dtype == np.uint8 and 0 < b.sum() < 20 and fingerprint_bits("junk(").sum() == 0


def test_featurize_bins_fragments_and_losses():
    import torch
    from casmi.fingerprint import featurize, net
    p = torch.from_numpy(np.stack([top_peaks([100.0, 150.5, 300.0], [1.0, 0.5, 0.2], 320.0)]))
    m = torch.from_numpy(np.stack([meta_row(320.0, [20.0], True, "[M+H]+")]))
    x = featurize(p, m)
    assert torch.nonzero(x[0, :1000]).flatten().tolist() == [100, 150, 300]
    assert torch.nonzero(x[0, 1000:1500]).flatten().tolist() == [20, 169, 220]  # 320 - fragment
    assert net()(x).shape == (1, 2048)


def test_merge_sums_peaks_and_averages_meta():
    import torch
    from casmi.fingerprint import NFRAG, NLOSS, merge
    F = NFRAG + NLOSS
    f = torch.zeros(1, 3, F + 13)
    f[0, 0, 100], f[0, 1, 100], f[0, 1, 200], f[0, 2, 300] = 1.0, 1.0, 0.5, 9.0  # spectrum 3 is masked out
    f[0, 0, F], f[0, 1, F] = 0.2, 0.4
    x = merge(f, torch.tensor([[True, True, False]]))
    assert x[0, 100] == 1.0 and x[0, 200] == 0.25 and x[0, 300] == 0  # summed, re-normalised, mask respected
    assert abs(x[0, F] - 0.3) < 1e-6  # meta averaged


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
