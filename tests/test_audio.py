"""Speech is levelled all the way through a shot, not only on average."""
import numpy as np

from avd import audio


def talking(seconds: float, db: float, seed: int) -> np.ndarray:
    """Speech-like sound: bursts of noise, four syllables a second, at a given loudness."""
    rng = np.random.default_rng(seed)
    n = int(seconds * audio.SR)
    t = np.arange(n) / audio.SR
    env = np.clip(np.sin(2 * np.pi * 4 * t), 0, None) ** 2
    x = rng.normal(size=n) * env
    x *= audio.db_to_gain(db) / max(1e-9, float(np.sqrt((x ** 2).mean())))
    return np.stack([x, x], axis=1).astype(np.float32)


def test_a_far_voice_and_a_near_one_end_up_close_in_level():
    far, near = talking(4, -42, 1), talking(4, -12, 2)
    pause = np.zeros((audio.SR, 2), np.float32)
    out = audio.level(np.concatenate([far, pause, near]), -18.0)
    a, b = out[: 4 * audio.SR], out[5 * audio.SR:]
    before = audio.loudness_db(near) - audio.loudness_db(far)
    after = audio.loudness_db(b[audio.SR:]) - audio.loudness_db(a[audio.SR:])
    assert before > 28 and abs(after) < 12  # 30 dB apart before, a few dB after
    assert abs(audio.loudness_db(a[audio.SR:]) + 18) < 8 and abs(audio.loudness_db(b[audio.SR:]) + 18) < 8


def test_a_shriek_never_passes_the_ceiling_and_silence_is_not_pumped_up():
    x = talking(3, -24, 3)
    x[int(1.5 * audio.SR): int(1.6 * audio.SR)] = 0.98  # a sudden shriek, almost full scale
    out = audio.level(x, -18.0)
    assert np.abs(out).max() <= audio.db_to_gain(-2.0) * 1.05
    hiss = (np.random.default_rng(4).normal(size=(3 * audio.SR, 2)) * 1e-4).astype(np.float32)
    assert audio.loudness_db(audio.level(hiss, -18.0)) < audio.loudness_db(hiss) + 21  # no more than the largest boost


def test_the_mix_never_reaches_full_scale():
    x = talking(2, -12, 5) * 4  # far too loud: would clip
    out = audio.limit(x)
    assert np.abs(out).max() <= audio.db_to_gain(-1.0) + 1e-6
    quiet = talking(2, -30, 6)
    assert np.allclose(audio.limit(quiet), quiet)  # sound well under the ceiling is left alone
