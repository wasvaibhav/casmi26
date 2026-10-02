"""Run: python -m tests.test_frag"""
from casmi.frag import explained

CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
DECOY = "CC(=O)Nc1nc(C)c(C(N)=O)n1C"  # similar size and atoms, different connectivity


def test_explains_real_fragments_not_noise():
    real = explained(CAFFEINE, [138.0662, 110.0713, 195.0877], [1.0, 0.5, 0.3], 195.0877, True)
    assert 0.5 < real <= 1.0, real
    assert explained(CAFFEINE, [101.0, 77.0], [1.0, 1.0], 195.0877, True) == 0.0
    assert explained("not a smiles", [138.0662], [1.0], 195.0877, True) == 0.0


def test_prefers_true_structure_over_decoy():
    peaks = ([138.0662, 110.0713, 83.0604], [1.0, 0.6, 0.3])
    assert explained(CAFFEINE, *peaks, 195.0877, True) > explained(DECOY, *peaks, 195.0877, True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
