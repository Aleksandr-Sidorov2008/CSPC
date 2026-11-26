import pandas as pd


def main():
    df = pd.read_csv("results/events.csv")

    lines = ["=== SEISMOLOGICAL OBSERVATORY EVENT REPORT ===\n"]
    for _, row in df.iterrows():
        lines.append(
            f"Record: {row['file']}\n"
            f"  - P-wave arrival (t_P):   {row['t_P_s']:.3f} s\n"
            f"  - S-wave arrival (t_S):   {row['t_S_s']:.3f} s\n"
            f"  - Epicentral distance R:  {row['R_km']:.2f} km\n"
            f"  - Origin time (t_0):      {row['origin_time_s']:.3f} s\n"
            f"  - Peak Ground Velocity:   {row['PGV_cms']:.4f} cm/s\n"
            f"  - Estimated Magnitude M:  {row['M']:.2f}\n"
        )

    closer = df.loc[df["R_km"].idxmin()]
    stronger = df.loc[df["M"].idxmax()]

    lines.append("--- COMPARISON SUMMARY ---")
    lines.append(f"Closer earthquake:   {closer['file']} (R = {closer['R_km']:.2f} km)")
    lines.append(f"Stronger earthquake: {stronger['file']} (M = {stronger['M']:.2f})")

    report_text = "\n".join(lines) + "\n"
    with open("results/report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    print("Saved results/report.txt:")
    print(report_text)


if __name__ == "__main__":
    main()