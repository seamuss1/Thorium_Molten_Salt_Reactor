"""What a cavity case declares: the salt, its nuclear data, the box and the event."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from thorium_reactor.cavity.slabs import Box

#: Fluxes and precursors are held in units of this many per square or cubic metre
#: and second, which keeps single precision away from its limits.
FLUX_UNIT = 1.0e18


@dataclass(frozen=True)
class Material:
    """Group constants per metre at the reference density, ordered from fast to thermal."""

    diffusion: np.ndarray
    removal: np.ndarray
    scatter: np.ndarray
    production: np.ndarray
    fission: np.ndarray
    prompt: np.ndarray
    delayed: np.ndarray
    inverse_speed: np.ndarray
    beta: np.ndarray
    decay: np.ndarray
    energy_per_fission: float

    @property
    def groups(self) -> int:
        return len(self.diffusion)

    @classmethod
    def from_config(cls, data: Mapping[str, Any]) -> Material:
        """``data`` is in centimetres, as nuclear data libraries are."""

        def values(name: str) -> np.ndarray:
            return np.array(data[name], dtype=float)

        groups = len(data["total_per_cm"])
        scatter = np.zeros((groups, groups))
        for source, row in enumerate(data["scatter_per_cm"]):
            if len(row) != groups - source:
                raise ValueError(
                    f"scatter_per_cm row {source + 1} needs {groups - source} values, from its group down."
                )
            scatter[source, source:] = row
        beta = values("delayed_fractions")
        material = cls(
            diffusion=values("diffusion_cm") / 100.0,
            removal=(values("total_per_cm") - np.diag(scatter)) * 100.0,
            scatter=np.triu(scatter, 1) * 100.0,
            production=values("neutrons_per_fission") * values("fission_per_cm") * 100.0,
            fission=values("fission_per_cm") * 100.0,
            prompt=values("prompt_spectrum") * (1.0 - beta.sum()),
            delayed=values("delayed_spectrum"),
            inverse_speed=values("inverse_speed_s_per_cm") * 100.0,
            beta=beta,
            decay=values("decay_constants_per_s"),
            energy_per_fission=float(data["energy_per_fission_j"]),
        )
        positive = (material.diffusion, material.removal, material.inverse_speed, material.decay)
        if any(np.any(~(array > 0.0)) for array in positive):
            raise ValueError("Diffusion, removal, inverse speeds and decay constants must be positive.")
        if len(material.beta) != len(material.decay):
            raise ValueError("Every delayed family needs a fraction and a decay constant.")
        return material


@dataclass(frozen=True)
class Salt:
    density: float
    viscosity: float
    heat_capacity: float
    expansion: float
    prandtl: float
    schmidt: float
    reference_k: float
    #: Heat taken out per cubic metre and kelvin above the reference temperature.
    cooling: float


@dataclass(frozen=True)
class CavityProblem:
    box: Box
    material: Material
    salt: Salt
    power_w: float
    lid_speed: float
    #: Vreman's constant; zero solves the flow without a turbulence model.
    eddy_constant: float = 0.0
    turbulent_prandtl: float = 0.85
    #: Fractions of the fission power released later, and how fast.
    decay_heat: tuple[tuple[float, float], ...] = ()
    gravity: float = 9.81

    @property
    def scalars(self) -> int:
        """Transported quantities: temperature, precursors, decay heat."""
        return 1 + len(self.material.beta) + len(self.decay_heat)
