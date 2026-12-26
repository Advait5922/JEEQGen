"""
What one clip costs: GPU time on the machine that rendered it + the tokens spent writing its scene.

Colab bills a runtime in compute units (CU) for every hour it is CONNECTED, busy or idle. Measured burn rates
(McCormick, March 2026; Colab shows the live rate in its resource panel): T4 1.19 CU/h, L4 1.71 CU/h,
A100 40GB 5.40 CU/h. 1 CU = $0.10 (Colab Pro / pay-as-you-go). Override with ANIMATOR_CU_PER_HOUR_<GPU>
(e.g. ANIMATOR_CU_PER_HOUR_L4=1.8) and ANIMATOR_USD_PER_CU.
A laptop render costs no money (electricity ignored) but its time is still recorded.
"""
import os
import re

CU_PER_HOUR = {"H100": 11.0, "A100": 5.40, "L4": 1.71, "T4": 1.19, "V100": 4.9, "CPU": 0.07}


def usd_per_cu() -> float:
    return float(os.getenv("ANIMATOR_USD_PER_CU", "0.10"))


def gpu_key(name: str) -> str:
    n = str(name or "").upper()
    for k in ("H100", "A100", "L4", "T4", "V100"):
        if re.search(r"\b" + k + r"\b", n):
            return k
    return ""


def cu_rate(gpu_name: str, host: str = "") -> float:
    k = gpu_key(gpu_name)
    if not k:
        return CU_PER_HOUR["CPU"] if host == "colab" else 0.0
    return float(os.getenv(f"ANIMATOR_CU_PER_HOUR_{k}", CU_PER_HOUR[k]))


def gpu_cost(gpu_name: str, seconds: float, host: str = "") -> dict:
    """Compute units and USD for `seconds` of an allocated runtime."""
    if host not in ("colab", "cloud"):
        return {"cu": 0.0, "usd": 0.0, "rate_cu_h": 0.0}
    rate = cu_rate(gpu_name, host)
    cu = rate * max(0.0, seconds) / 3600.0
    return {"cu": round(cu, 5), "usd": round(cu * usd_per_cu(), 5), "rate_cu_h": rate}
