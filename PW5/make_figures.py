import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, find_peaks
from analyse import bandpass, envelope, analyse


def main():
    os.makedirs("figures", exist_ok=True)
    df = pd.read_csv("data/seismogram_A.csv")
    t = df["time_s"].to_numpy()
    Z = df["Z"].to_numpy()
    N = df["N"].to_numpy()
    E = df["E"].to_numpy()
    fs = 1.0 / (t[1] - t[0])

    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    channels = [(Z * 1000, "Z (Vertical) [mm/s]", "tab:blue"),
                (N * 1000, "N (North-South) [mm/s]", "tab:green"),
                (E * 1000, "E (East-West) [mm/s]", "tab:orange")]

    for ax, (sig, label, color) in zip(axes, channels):
        ax.plot(t, sig, color=color, linewidth=0.7)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)

    axes[0].set_title("Step 1: Three-Component Seismogram A (mm/s)")
    axes[-1].set_xlabel("Time [s]")
    plt.tight_layout()
    plt.savefig("figures/step1_channels.png", dpi=150)
    plt.close()

    mask_60 = t <= 60.0
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    for ax, (sig, label, color) in zip(axes, channels):
        ax.plot(t[mask_60], sig[mask_60], color=color, linewidth=0.8)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    axes[0].set_title("Step 1 (Zoom): First 60 s Background Noise (Station is NOT completely still)")
    axes[-1].set_xlabel("Time [s]")
    plt.tight_layout()
    plt.savefig("figures/step1_zoom_60s.png", dpi=150)
    plt.close()

    N_samples = len(Z)
    X_Z = np.fft.fft(Z)
    freqs = np.fft.fftfreq(N_samples, d=1.0 / fs)
    amp_Z = np.abs(X_Z) / N_samples * 2.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(np.arange(N_samples), amp_Z, linewidth=0.7)
    axes[0].set_title("Step 2a: FFT Amplitude vs Array Index")
    axes[0].set_xlabel("Array Index k")
    axes[0].set_ylabel("Amplitude [m/s]")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(freqs, amp_Z, linewidth=0.7, color="tab:purple")
    axes[1].set_title("Step 2a: FFT Amplitude vs Frequency (fftfreq)")
    axes[1].set_xlabel("Frequency [Hz]")
    axes[1].set_ylabel("Amplitude [m/s]")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/step2a_fft_index_vs_freq.png", dpi=150)
    plt.close()

    Z_quiet = Z[mask_60]
    N_q = len(Z_quiet)
    f_q = np.fft.fftfreq(N_q, d=1.0 / fs)
    amp_q = np.abs(np.fft.fft(Z_quiet)) / N_q * 2.0

    pos_full = freqs > 0
    pos_q = f_q > 0

    plt.figure(figsize=(9, 5))
    plt.loglog(freqs[pos_full], amp_Z[pos_full], label="Whole record (Earthquake + Noise)", alpha=0.8)
    plt.loglog(f_q[pos_q], amp_q[pos_q], label="First 60 s (Background / Microseism)", alpha=0.85)
    plt.axvspan(0.5, 10.0, color="gold", alpha=0.2, label="Pass-band [0.5, 10] Hz")
    plt.title("Step 2b: Log-Log Amplitude Spectrum (Quiet vs Whole Record)")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Amplitude [m/s]")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/step2b_loglog_spectrum.png", dpi=150)
    plt.close()

    reconstructed = np.fft.ifft(np.fft.fft(Z)).real
    assert np.allclose(reconstructed, Z), "IFFT(FFT(Z)) does not match Z!"
    print("Step 3a check passed: np.allclose(ifft(fft(Z)).real, Z) == True")

    Z_clean = bandpass(Z, fs, a=0.5, b=10.0)
    N_clean = bandpass(N, fs, a=0.5, b=10.0)
    E_clean = bandpass(E, fs, a=0.5, b=10.0)
    removed = Z - Z_clean

    plt.figure(figsize=(11, 4))
    plt.plot(t, removed * 1000, color="tab:red", linewidth=0.7)
    plt.title("Step 3c: Removed Signal (Z - Z_clean) [mm/s] — Microseism & High-Freq Noise")
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude [mm/s]")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/step3c_removed_noise.png", dpi=150)
    plt.close()

    env_005 = envelope(Z_clean, fs, 0.05)
    env_050 = envelope(Z_clean, fs, 0.5)
    env_500 = envelope(Z_clean, fs, 5.0)

    plt.figure(figsize=(11, 4.5))
    plt.plot(t, env_005 * 1000, label="Window = 0.05 s (too noisy/jagged)", alpha=0.6, linewidth=0.8)
    plt.plot(t, env_050 * 1000, label="Window = 0.5 s (balanced)", color="black", linewidth=1.3)
    plt.plot(t, env_500 * 1000, label="Window = 5.0 s (over-smoothed, smears start)", color="tab:red", linewidth=1.5)
    plt.title("Step 4: Effect of Window Length on Z Envelope")
    plt.xlabel("Time [s]")
    plt.ylabel("Envelope [mm/s]")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/step4_envelopes_comparison.png", dpi=150)
    plt.close()

    res_A = analyse("data/seismogram_A.csv")
    t_P = res_A["t_P_s"]
    t_S = res_A["t_S_s"]
    t_peak = res_A["t_H_peak_s"]

    horiz_clean = np.sqrt(N_clean**2 + E_clean**2)
    env_H = envelope(horiz_clean, fs, 0.5)

    fig, axes = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
    plot_items = [
        (Z_clean * 1000, "Filtered Z [mm/s]", "tab:blue"),
        (N_clean * 1000, "Filtered N [mm/s]", "tab:green"),
        (E_clean * 1000, "Filtered E [mm/s]", "tab:orange"),
        (env_H * 1000, "Horiz. Envelope [mm/s]", "black"),
    ]
    for ax, (sig, label, color) in zip(axes, plot_items):
        ax.plot(t, sig, color=color, linewidth=0.8)
        ax.axvline(t_P, color="crimson", linestyle="--", linewidth=1.3, label=f"t_P = {t_P:.2f} s")
        ax.axvline(t_S, color="darkviolet", linestyle="--", linewidth=1.3, label=f"t_S = {t_S:.2f} s")
        ax.axvline(t_peak, color="teal", linestyle=":", linewidth=1.3, label=f"H peak = {t_peak:.2f} s")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)

    axes[0].legend(loc="upper right")
    axes[0].set_title("Step 5: P-Wave Arrival (t_P), S-Wave Arrival (t_S), and Max Shaking Peak")
    axes[-1].set_xlabel("Time [s]")
    plt.tight_layout()
    plt.savefig("figures/step5_arrivals.png", dpi=150)
    plt.close()

    f_spec, ts_spec, Sxx = spectrogram(Z, fs=fs, nperseg=256)
    freq_mask = f_spec <= 10.0

    plt.figure(figsize=(11, 4.8))
    plt.pcolormesh(ts_spec, f_spec[freq_mask], 10 * np.log10(Sxx[freq_mask] + 1e-20), shading="gouraud", cmap="viridis")
    plt.axvline(t_P, color="white", linestyle="--", linewidth=1.2, label=f"t_P ({t_P:.1f} s)")
    plt.axvline(t_S, color="cyan", linestyle="--", linewidth=1.2, label=f"t_S ({t_S:.1f} s)")
    plt.colorbar(label="Power Spectral Density [dB]")
    plt.title("Step 7: Spectrogram of Raw Z Channel (0–10 Hz)")
    plt.xlabel("Time [s]")
    plt.ylabel("Frequency [Hz]")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("figures/step7_spectrogram.png", dpi=150)
    plt.close()

    print("All figures saved to figures/!")


if __name__ == "__main__":
    main()