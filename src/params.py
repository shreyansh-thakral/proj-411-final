"""Model parameters from report Table 1 (Bortfeld et al., Secs. 4.1-4.2)."""
from dataclasses import dataclass
import math

N = 30            # number of treatment days
AB_T = 10.0       # tumour alpha/beta ratio [Gy]
AB_O = 3.0        # organ-at-risk alpha/beta ratio [Gy]
ALPHA_T = 0.3     # tumour linear kill parameter [1/Gy]
GAMMA = 0.7       # fraction of the dose reaching the organ-at-risk
C = 61.6          # organ-at-risk BED limit [Gy]
D_MAX = 6.0       # daily dose limit [Gy] (report Eq. 9: 0 <= d_k <= D_MAX)
X_INF = 5e12      # Gompertz carrying capacity [cells]


@dataclass(frozen=True)
class TumourCase:
    """A tumour type: initial size X0 [cells] and Gompertz rate b [1/day]."""
    name: str
    X0: float
    b: float


SLOW = TumourCase("slow", X0=4e6, b=math.exp(-6.92))
FAST = TumourCase("fast", X0=6e11, b=math.exp(-5.03))
CASES = (FAST, SLOW)
