def pkd_to_kd_um(pkd: float) -> float:
    kd_m = 10 ** (-pkd)
    kd_um = kd_m * 1e9
    return kd_um

for pkd in [4.62, 6.0, 9.0]:
    print(f"pKD={pkd} → KD={pkd_to_kd_um(pkd):.4f} μM")