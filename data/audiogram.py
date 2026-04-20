import numpy as np

def apply_audiogram_filter(signal, sample_rate: int, audiogram_data: list[tuple[int, int]]):
    """Applies the given audiogram hearing loss levels to the input signal."""

    N = len(signal)
    yf = np.fft.rfft(signal)
    xf = np.fft.rfftfreq(N, 1 / sample_rate)

    # Convert audiogram to linear gains
    af_freqs = [item[0] for item in audiogram_data]
    af_gains_lin = [10**(-item[1] / 20) for item in audiogram_data]
    # Interpolate: map our audiogram points to the FFT bins
    gain_mask = np.interp(xf, af_freqs, af_gains_lin)
    yf_filtered = yf * gain_mask

    return np.fft.irfft(yf_filtered, n=N)