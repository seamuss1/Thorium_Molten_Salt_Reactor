"""The neutron flux in the cavity: criticality, and its evolution in time.

A step solves the balance of all energy groups in every cell, implicitly in time,
by multigrid cycles. What is left after a cycle is mostly a wrong amplitude, since
a reactor is within a fraction of a percent of having none that is right. So after
each cycle the amplitudes of the groups are set from the balance of neutrons in the
whole box, which is summed and solved in double precision.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from thorium_reactor.accelerators import BackendUnavailable
from thorium_reactor.cavity.multigrid import FluxSolver, level_arguments
from thorium_reactor.cavity.problem import FLUX_UNIT, Material
from thorium_reactor.cavity.slabs import Box, Field, Launch, Launcher, Slab, reduced
from thorium_reactor.opencl_device import OpenCLDevice

#: How much the multigrid weakens fission on its coarse levels; see FluxSolver. Meshes
#: of four cells a side overestimate the multiplication factor by 0.6%. Weakening by
#: much more than that slows down the convergence of the flux's overall shape.
FISSION_SHIFT = 0.02
#: Below this, a change that no longer halves from cycle to cycle is rounding: on fine
#: meshes single precision resolves the balance of a cell to about this much.
ROUNDING = 1.0e-5


def material_defines(device: OpenCLDevice, material: Material) -> dict[str, str]:
    tables = {
        "DIFFUSION": material.diffusion,
        "REMOVAL": material.removal,
        "FISSION": material.production,
        "FISSIONS": material.fission,
        "PROMPT": material.prompt,
        "DELAYED": material.delayed,
        "INVERSE_SPEED": material.inverse_speed,
    }
    lines = [
        f"constant const REAL {name}[] = {{{', '.join(map(device.literal, values))}}};"
        for name, values in tables.items()
    ]
    rows = ", ".join("{" + ", ".join(map(device.literal, row)) + "}" for row in material.scatter)
    lines.append(f"constant const REAL SCATTER[][{material.groups}] = {{{rows}}};")
    return {"GROUPS": str(material.groups), "MATERIAL_TABLES": " ".join(lines)}


def fundamental(box: Box, material: Material) -> tuple[list[np.ndarray], float]:
    """Profiles along z, y and x of the lowest mode of a bare box, and its buckling.

    It is close to the shape of the flux, and as close to the importance of a neutron.
    """
    # The flux would vanish about two diffusion coefficients beyond a wall.
    beyond = 2.0 * float(material.diffusion.mean())
    profiles, buckling = [], 0.0
    for count, size, mirrored in ((box.nz, box.dz, False), (box.ny, box.dy, box.flat), (box.nx, box.dx, False)):
        wave = 0.0 if mirrored else np.pi / (count * size + 2.0 * beyond)
        buckling += wave**2
        profiles.append(np.ones(count) if mirrored else np.sin(wave * ((np.arange(count) + 0.5) * size + beyond)))
    return profiles, buckling


@dataclass(frozen=True)
class Balance:
    """Sums over the box, per group. ``weighted``, ``plain`` and ``leakage`` count importance
    times density times flux, importance times flux, and what is lost of it by diffusion and
    leakage; ``total`` is density times flux. ``lean`` says how far the flux leans along x, y
    and z, as a share of the box."""

    weighted: np.ndarray
    plain: np.ndarray
    leakage: np.ndarray
    total: np.ndarray
    lean: np.ndarray


class NeutronSolver:
    """The flux on every slab, and the state of the reactor that goes with it."""

    def __init__(self, box: Box, slabs: Sequence[Slab], programs: Sequence[Any], material: Material) -> None:
        if not all(slab.device.has_float64 for slab in slabs):
            raise BackendUnavailable(
                f"{slabs[0].device.device_label} has no float64 support, which the neutron balance needs."
            )
        self.box, self.slabs, self.material = box, list(slabs), material
        groups, wide = material.groups, slabs[0].device.wide
        # The kernels' own constants, so that host and device solve the same balance.
        real = slabs[0].device.real
        self._removal, self._production, self._fission, self._prompt, self._delayed, self._inverse_speed = (
            np.asarray(values, dtype=real).astype(float)
            for values in (
                material.removal,
                material.production,
                material.fission,
                material.prompt,
                material.delayed,
                material.inverse_speed,
            )
        )
        self._scatter = np.asarray(material.scatter, dtype=real).astype(float)
        self.solver = FluxSolver(box, slabs, programs, groups=groups, shift=FISSION_SHIFT)
        self.flux, self.density = self.solver.flux, self.solver.density
        #: The flux is ``scale`` times what the devices hold, group by group.
        self.scale = np.ones(groups)
        self.multiplication = 1.0
        self.power_w = 0.0
        self._columns = [slab.device.buffer((box.plane, 4 * groups + 3), wide) for slab in slabs]
        self._balance_sums = reduced(slabs, programs, self._columns, box.plane, 4 * groups + 3)
        self._programs = list(programs)
        self._launch = Launcher()
        self._left_behind = np.zeros(groups)
        self._weighed = [slab.device.buffer((box.plane, 1), wide) for slab in slabs]
        self._weighed_sums = reduced(slabs, programs, self._weighed, box.plane, 1)
        (along_z, along_y, along_x), _ = fundamental(box, material)
        # The ghost planes beyond the walls are not looked at.
        along_z = np.pad(along_z, 1)
        self._importance = [
            slab.device.constant(
                np.concatenate([along_x, along_y, along_z[slab.below : slab.below + slab.nz + 2]]).astype(real)
            )
            for slab in slabs
        ]
        #: Watts per fission in the units of the flux.
        self._watts = material.energy_per_fission * FLUX_UNIT
        self.last_change = np.inf
        self._balances = [
            Launch(
                slab,
                program,
                "flux_balance",
                (box.nx, box.ny),
                self.flux.buffers[n],
                self.density.buffers[n],
                *level_arguments(box, slab),
                np.int32(box.flat),
                self._importance[n],
                np.int32(box.nz),
                self._columns[n],
            )
            for n, (slab, program) in enumerate(zip(slabs, programs))
        ]

    def start(self, power_w: float) -> None:
        """The flux of a bare homogeneous box, which is close to the solution already.

        A flat flux would not do: its leakage puts the first estimate of the
        multiplication factor so far off that the cycles run away.
        """
        self.power_w = power_w
        box, material = self.box, self.material
        (along_z, along_y, along_x), buckling = fundamental(box, material)
        loss = np.diag(material.diffusion * buckling + material.removal) - material.scatter.T
        spectrum = np.linalg.solve(loss, material.prompt)
        cells = along_z.sum() * along_y.sum() * along_x.sum()
        power = float(material.fission @ spectrum) * cells * box.volume * self._watts
        across = (along_y[:, None] * along_x).astype(np.float32)
        shape = along_z.astype(np.float32)[:, None, None] * across
        self.restore(
            lambda group: shape * np.float32(spectrum[group] * power_w / power), float(material.production @ spectrum)
        )

    def restore(self, flux: Callable[[int], np.ndarray], multiplication: float) -> None:
        """Take ``flux(group)`` for every group, and the factor that goes with it."""
        self.flux.fill(flux)
        self.flux.exchange()
        self.scale[:] = 1.0
        self._set_scale()
        self.multiplication = multiplication

    def _set_scale(self) -> None:
        for slab, buffer in zip(self.slabs, self.solver.scales):
            slab.device.cl.enqueue_copy(slab.device.queue, buffer, self.scale.astype(slab.device.real))

    def _sum_up(self) -> Balance:
        """The balance of what the devices hold; waits for them."""
        for launch in self._balances:
            launch()
        sums = self._balance_sums().sum(axis=0)
        if not np.all(np.isfinite(sums)):
            raise FloatingPointError("The neutron flux is no longer finite.")
        weighted, plain, leakage, total = sums[:-3].reshape(4, -1) * self.box.volume
        return Balance(weighted, plain, leakage, total, lean=sums[-3:] * self.box.volume / total.sum())

    def _amplitudes(self, balance: Balance, late: float, inertia: float, held_power: float | None) -> np.ndarray:
        """Scale factors with which every group's neutrons balance over the box.

        With ``held_power`` the multiplication factor follows from the balance;
        otherwise it is given and the power follows. ``late`` is the delayed source
        before division by the multiplication factor.
        """
        weighted = balance.weighted
        loss = np.diag(balance.leakage + self._removal * weighted + inertia * self._inverse_speed * balance.plain)
        loss -= (self._scatter * weighted[:, None]).T
        born = np.outer(self._prompt, self._production * weighted)
        known = self._delayed * late
        if held_power is None:
            inverse = 1.0 / self.multiplication
            known = inverse * known + inertia * self._inverse_speed * self._left_behind
            return np.linalg.solve(loss - inverse * born, known)
        heat = self._fission * balance.total * self._watts
        # Prompt neutrons alone give a first shape and factor, exactly.
        shape = np.linalg.solve(loss, self._prompt)
        inverse = 1.0 / float((self._production * weighted) @ shape)
        shape *= held_power / float(heat @ shape)
        # Newton's method for the shape and 1/k together, with the power as the last
        # equation. By itself the balance would be singular at the factor just found.
        system = np.zeros((len(shape) + 1,) * 2)
        system[-1, :-1] = heat
        for _ in range(50):
            system[:-1, :-1] = loss - inverse * born
            system[:-1, -1] = -(born @ shape + known)
            defect = np.append(loss @ shape - inverse * (born @ shape + known), heat @ shape - held_power)
            change = np.linalg.solve(system, defect)
            shape, inverse = shape - change[:-1], inverse - change[-1]
            if abs(change[-1]) < 1.0e-14 * inverse:
                break
        self.multiplication = float(1.0 / inverse)
        return shape

    def solve(
        self,
        delayed: Field,
        part: int,
        *,
        dt: float | None = None,
        held_power: float | None = None,
        tolerance: float = 1.0e-6,
        most_cycles: int = 40,
    ) -> int:
        """Bring the flux into balance with the current density and delayed source.

        Part ``part`` of ``delayed`` holds the decays of precursors per cell. With ``dt`` the flux of
        the previous step enters; without, the balance is that of a steady state.
        Returns the number of multigrid cycles.
        """
        inertia = 1.0 / dt if dt else 0.0
        self.solver.coarsen_density()
        skip = [delayed.pad * self.box.plane + part * delayed.length(slab) for slab in self.slabs]
        late = self._weigh(delayed, skip)
        balance = self._sum_up()
        self._left_behind = balance.plain * self.scale
        if dt:
            self._write_rhs(delayed, skip, inertia)
        for used in range(1, most_cycles + 1):
            before = self.scale = self._amplitudes(balance, late, inertia, held_power)
            self._set_scale()
            if not dt:
                self._write_rhs(delayed, skip, inertia)
            self.solver.set_operator(fission=1.0 / self.multiplication, inertia=inertia)
            self.solver.cycle()
            before, leaned = balance.total * before, balance.lean
            balance = self._sum_up()
            changes = np.append(balance.total / before - 1.0, balance.lean - leaned)
            previous, self.last_change = self.last_change, float(np.max(np.abs(changes)))
            stalled = self.last_change < ROUNDING and used > 1 and self.last_change > 0.5 * previous
            if self.last_change < tolerance or stalled:
                break
        else:
            raise FloatingPointError(f"The neutron flux did not settle within {most_cycles} multigrid cycles.")
        self.scale = self._amplitudes(balance, late, inertia, held_power)
        self._set_scale()
        total = balance.total * self.scale
        if not np.all(total > 0.0):
            # Above prompt critical an implicit step has no positive solution unless it is tiny.
            raise FloatingPointError("The reactor went prompt critical within one step. Use a smaller run.courant.")
        self.power_w = float(self._fission @ total) * self._watts
        return used

    def _write_rhs(self, delayed: Field, skip: list[int], inertia: float) -> None:
        real = self.slabs[0].device.real.type
        for n, (slab, program) in enumerate(zip(self.slabs, self._programs)):
            self._launch(
                slab,
                program,
                "flux_source",
                (slab.nz * self.box.plane,),
                delayed.buffers[n],
                np.uint32(skip[n]),
                self.flux.buffers[n],
                self.solver.scales[n],
                np.uint32(self.box.plane),
                np.uint32(self.flux.length(slab)),
                real(1.0 / self.multiplication),
                real(inertia),
                self.solver.rhs.buffers[n],
            )

    def _weigh(self, field: Field, skip: list[int]) -> float:
        """The sum over the box of a field times the importance of a neutron."""
        for n, (slab, program) in enumerate(zip(self.slabs, self._programs)):
            self._launch(
                slab,
                program,
                "weigh",
                (self.box.nx, self.box.ny),
                field.buffers[n],
                np.uint32(skip[n]),
                *level_arguments(self.box, slab)[:-1],
                self._importance[n],
                self._weighed[n],
            )
        return float(self._weighed_sums().sum()) * self.box.volume

    def write_sources(self, sources: Field) -> None:
        """Neutrons and heat from fission into the first two parts of ``sources``."""
        real = self.slabs[0].device.real.type
        for n, (slab, program) in enumerate(zip(self.slabs, self._programs)):
            self._launch(
                slab,
                program,
                "fission_source",
                (slab.nz * self.box.plane,),
                self.flux.buffers[n],
                self.solver.scales[n],
                self.density.buffers[n],
                np.uint32(self.box.plane),
                np.uint32(self.flux.length(slab)),
                sources.buffers[n],
                np.uint32(sources.pad * self.box.plane),
                np.uint32(sources.length(slab)),
                real(self._watts),
            )

    @property
    def reactivity_pcm(self) -> float:
        """What the multiplication factor held or found stands for."""
        return (1.0 - 1.0 / self.multiplication) * 1.0e5
