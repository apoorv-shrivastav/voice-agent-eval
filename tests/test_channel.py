import numpy as np

from vae.channel import Channel, _speech_power, add_noise, apply, mu_law


def _tone(sr=16000, seconds=1.0):
    t = np.arange(int(sr * seconds)) / sr
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_snr_is_close_to_target():
    x = _tone()
    rng = np.random.default_rng(0)
    y = add_noise(x, 10.0, rng)
    noise = y - x
    snr = 10 * np.log10(_speech_power(x) / np.mean(noise**2))
    assert abs(snr - 10.0) < 0.5


def test_phone_channel_is_8khz():
    y, sr = apply(_tone(), 16000, Channel("phone", "phone", 15.0), seed=1)
    assert sr == 8000
    assert len(y) == 8000


def test_clean_channel_is_16khz_and_deterministic():
    a, sr = apply(_tone(22050), 22050, Channel("clean"))
    b, _ = apply(_tone(22050), 22050, Channel("clean"))
    assert sr == 16000 and np.allclose(a, b)


def test_mu_law_roundtrip_error_is_small():
    x = np.linspace(-0.9, 0.9, 1000).astype(np.float32)
    assert np.max(np.abs(mu_law(x) - x)) < 0.03
