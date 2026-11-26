import os
import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def bandpass(x: np.ndarray, fs: float, a: float = 0.5, b: float = 10.0) -> np.ndarray:
    N = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(N, d=1.0 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


def envelope(x: np.ndarray, fs: float, window_sec: float = 0.5) -> np.ndarray:
    w = max(1, int(round(window_sec * fs)))
    kernel = np.ones(w) / w
    return np.convolve(np.abs(x), kernel, mode="same")


def analyse(csv_file: str, a: float = 0.5, b: float = 10.0) -> dict:
    
    df = pd.read_csv(csv_file)
    t = df["time_s"].to_numpy()
    Z = df["Z"].to_numpy()
    N = df["N"].to_numpy()
    E = df["E"].to_numpy()

    fs = 1.0 / (t[1] - t[0])

    Z_clean = bandpass(Z, fs, a=a, b=b)
    N_clean = bandpass(N, fs, a=a, b=b)
    E_clean = bandpass(E, fs, a=a, b=b)

    env_Z = envelope(Z_clean, fs, window_sec=0.5)
    horiz_clean = np.sqrt(N_clean**2 + E_clean**2)
    env_H = envelope(horiz_clean, fs, window_sec=0.5)

    idx_P = int(np.argmax(env_Z > 0.05 * np.max(env_Z)))
    t_P = float(t[idx_P])

    search_mask = t > (t_P + 2.0)
    valid_indices = np.where(search_mask)[0]
    rel_idx_S = int(np.argmax(env_H[valid_indices] > 0.10 * np.max(env_H)))
    idx_S = int(valid_indices[rel_idx_S])
    t_S = float(t[idx_S])

    peaks_H, _ = find_peaks(env_H, height=0.5 * np.max(env_H))
    t_peak_H = float(t[peaks_H[np.argmax(env_H[peaks_H])]]) if len(peaks_H) > 0 else float(t[np.argmax(env_H)])

    v_P = 6.2 
    v_S = 3.6  
    R = float((t_S - t_P) / (1.0 / v_S - 1.0 / v_P))
    t_origin = float(t_P - R / v_P)

    horiz_raw_cms = np.sqrt(N**2 + E**2) * 100.0
    PGV = float(np.max(horiz_raw_cms))
    M = float((np.log10(PGV) + np.log10(R) + 1.0) / 0.55)

    return {
        "file": os.path.basename(csv_file),
        "t_P_s": round(t_P, 3),
        "t_S_s": round(t_S, 3),
        "t_H_peak_s": round(t_peak_H, 3),
        "R_km": round(R, 2),
        "origin_time_s": round(t_origin, 3),
        "PGV_cms": round(PGV, 4),
        "M": round(M, 2),
    }


def main():
    os.makedirs("results", exist_ok=True)
    records = ["data/seismogram_A.csv", "data/seismogram_B.csv"]
    rows = [analyse(rec) for rec in records]
    results_df = pd.DataFrame(rows)
    results_df.to_csv("results/events.csv", index=False)
    print("Saved results/events.csv:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()