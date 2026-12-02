# SPDX-License-Identifier: GPL-3.0-only
"""Breakaway (stick-slip) friction for a jointed part, emulated with a capped position drive.

PhysX joints between free bodies have no static friction, and a damped velocity drive creeps under
any load. Instead the joint carries a stiff position drive whose force limit is the breakaway torque:
below it the drive holds the part with a deflection under breakaway / stiffness; above it the drive
saturates and resists with exactly the breakaway torque. Once per control step the runtime moves the
drive target so it trails a slipping joint by that deflection, so the part stays where it was turned.
"""


def breakaway_target(position, target, breakaway, stiffness):
    lag = breakaway / stiffness
    error = position - target
    if abs(error) <= lag:
        return target
    return position - lag if error > 0 else position + lag
