"""Gym-Khana 1.2.0 scalar ST limits, MIT (GYMKHANA-LICENSE).

Kept independent of the Gym package and decorators. export_runtime checks the
implementations against the locked wheel before emitting any player assets.
"""

def upper_accel_limit(vel, a_max, v_switch):
    """Compute the upper acceleration limit based on velocity.

    Above ``v_switch``, the maximum acceleration scales down inversely with
    speed to model the limit at which acceleration can no longer create wheel spin.

    Args:
        vel: Current velocity of the vehicle.
        a_max: Maximum allowed acceleration (symmetric).
        v_switch: Velocity above which the limit begins to scale down.

    Returns:
        Adjusted positive acceleration limit.
    """
    if vel > v_switch:
        pos_limit = a_max * (v_switch / vel)
    else:
        pos_limit = a_max

    return pos_limit


def accl_constraints(vel, a_long_d, v_switch, a_max, v_min, v_max):
    """Apply acceleration constraints based on velocity bounds and limits.

    Args:
        vel: Current velocity of the vehicle.
        a_long_d: Unconstrained desired acceleration in the direction of travel.
        v_switch: Velocity at which acceleration can no longer create wheel spin.
        a_max: Maximum allowed acceleration (symmetric).
        v_min: Minimum allowed velocity.
        v_max: Maximum allowed velocity.

    Returns:
        Constrained acceleration.
    """

    uac = upper_accel_limit(vel, a_max, v_switch)

    if (vel <= v_min and a_long_d <= 0) or (vel >= v_max and a_long_d >= 0):
        a_long = 0.0
    elif a_long_d <= -a_max:
        a_long = -a_max
    elif a_long_d >= uac:
        a_long = uac
    else:
        a_long = a_long_d

    return a_long


def steering_constraint(steering_angle, steering_velocity, s_min, s_max, sv_min, sv_max):
    """Apply steering constraints based on angle bounds and velocity limits.

    Args:
        steering_angle: Current steering angle of the vehicle.
        steering_velocity: Unconstrained desired steering velocity.
        s_min: Minimum steering angle.
        s_max: Maximum steering angle.
        sv_min: Minimum steering velocity.
        sv_max: Maximum steering velocity.

    Returns:
        Constrained steering velocity.
    """

    # constraint steering velocity
    if (steering_angle <= s_min and steering_velocity <= 0) or (steering_angle >= s_max and steering_velocity >= 0):
        steering_velocity = 0.0
    elif steering_velocity <= sv_min:
        steering_velocity = sv_min
    elif steering_velocity >= sv_max:
        steering_velocity = sv_max

    return steering_velocity
