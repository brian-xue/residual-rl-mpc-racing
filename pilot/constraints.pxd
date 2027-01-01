# Augment the Python implementation without altering its operations.
import cython
@cython.locals(pos_limit=double)
cpdef double upper_accel_limit(double vel, double a_max, double v_switch)
@cython.locals(a_long=double, uac=double)
cpdef double accl_constraints(double vel, double a_long_d, double v_switch,
                              double a_max, double v_min, double v_max)
cpdef double steering_constraint(double steering_angle, double steering_velocity,
                                 double s_min, double s_max, double sv_min, double sv_max)
