"""Shared geometry, reference, and plans. Only research sessions acquire a Gym environment."""

import numpy as np

from .geometry import TrackGeometry
from .reference import Reference, speed_plan, wall_safe_raceline
from .runtime import ROOT, runtime
from .sim import NOMINAL_PARAMS, make_env, plant_model, set_env_params, set_plant, vehicle_params


class Track:
    """Loaded once per process: env track, legal/wall geometry, fixed reference line."""

    def __init__(self, cfg):
        self.cfg = cfg
        set_plant(cfg.get("model", "st"), cfg.get("tire"))
        rc = cfg["reference"]
        if runtime is None:
            env = make_env(cfg["track"], 1.0, cfg["steer_mode"], cfg["dt"])
            source = env.track
        else:
            source = runtime.load_track(cfg["track"])
        self.geo = TrackGeometry(source, NOMINAL_PARAMS, {**cfg["geometry"], "track": cfg["track"]})
        self.half_width = self.geo.half_width
        c = source.centerline
        center = Reference(c.xs, c.ys, ds=0.05, smooth_sigma_m=0.15, kappa_sigma_m=0.3)
        self.info = {}
        if rc["source"] == "raceline":
            r = source.raceline_regular
            wall_dist = self.geo.centerline_wall_distance()
            reach = rc["wall_search_m"]
            hw, mg = NOMINAL_PARAMS["width"] / 2, rc["wall_margin_m"]

            def n_max(pts):  # allowed offset: inf where no wall within reach of the centerline point
                d = self.geo.wall_distance(pts)
                return np.where(d > reach, np.inf, d - hw - mg)

            xs, ys, n_raw, n_safe = wall_safe_raceline(np.c_[r.xs, r.ys], center, n_max, rc["offset_smooth_sigma_m"],
                                                       float(np.mean(np.diff(r.ss))), rc["wall_lookaround_m"])
            self.info.update(centerline_wall_distance_min_m=wall_dist, raw_offset_max=float(np.abs(n_raw).max()),
                             frac_points_changed=float(np.mean(np.abs(n_raw - n_safe) > 1e-3)),
                             max_shift_m=float(np.abs(n_raw - n_safe).max()))
        else:
            xs, ys = c.xs, c.ys
        if rc.get("line_file"):  # optional: a saved line (columns x, y) instead of the one above (pilot.line)
            xs, ys = np.loadtxt(ROOT / rc["line_file"], delimiter=",", comments="#", usecols=(0, 1)).T
        if rc.get("direction", "forward") == "reverse":  # the same line driven the other way, from the same first point
            xs, ys = (np.r_[z[0], np.asarray(z)[:0:-1]] for z in (xs, ys))
        elif rc.get("direction", "forward") != "forward":
            raise ValueError(f"reference.direction must be forward or reverse, got {rc['direction']!r}")
        self.ref = Reference(xs, ys, ds=rc["ds"], smooth_sigma_m=rc["smooth_sigma_m"], kappa_sigma_m=rc["kappa_sigma_m"])
        self.info.update(wall_cells_map=int(self.geo.n_wall_cells_map), wall_cells_kept=len(self.geo.wall_boxes),
                         centerline_frac_curve=float(self.geo.curve_mask.mean()))
        # perfect-tracking check of the reference itself (body on the line, heading = line heading)
        L = NOMINAL_PARAMS["lf"] + NOMINAL_PARAMS["lr"]
        clear, n_wall, n_off = [], 0, 0
        for i in range(0, self.ref.n, 2):
            x, y, p = self.ref.x[i], self.ref.y[i], self.ref.psi[i]
            off, wall, _ = self.geo.check(x, y, p, np.arctan(L * self.ref.kappa[i]))
            n_wall += wall
            n_off += off
            clear.append(self.geo.wall_clearance(x, y, p))
        self.info.update(source=rc["source"], length_m=self.ref.length, kappa_abs_max=float(np.abs(self.ref.kappa).max()),
                         perfect_tracking_wall_contacts=int(n_wall), perfect_tracking_off_track=int(n_off),
                         perfect_tracking_min_wall_clearance_m=float(np.min(clear)))
        self._plans = {}
        self._env_pool = {}  # idle simulator envs per (track, steer_mode, dt, plant): see acquire_env
        if runtime is None:
            self.release_env(env, self._env_key(cfg))

    @staticmethod
    def _env_key(cfg):
        return cfg["track"], cfg["steer_mode"], cfg["dt"], plant_model()

    def acquire_env(self, cfg, mu_scale, max_steps):
        """Simulator env for one lap: an idle env from an earlier lap of this process, re-parameterised, or a new one.

        ``make_env`` costs ~0.3 s (map, distance transform, raceline spline), more than stepping a whole lap with
        the Rust kernel. A reused env is reset by ``reset_to_state`` exactly like a new one and gets the lap's
        params and episode limit, so laps are bit-identical either way. Returns (env, pool key)."""
        key = self._env_key(cfg)
        idle = self._env_pool.get(key)
        if idle:
            env = idle.pop()
            set_env_params(env, vehicle_params(mu_scale))
            env.max_episode_steps = max_steps
        else:
            env = make_env(cfg["track"], mu_scale, cfg["steer_mode"], cfg["dt"], max_steps=max_steps)
        return env, key

    def release_env(self, env, key):
        self._env_pool.setdefault(key, []).append(env)

    def wall_side_clearance(self, cap=1.5):
        """(left, right): distance from each reference point to the first wall cell along the left / right normal
        of the reference line (``cap`` where there is none, e.g. on curves without walls). Computed once per
        track from its own walls (residual observation ``residual.obs_wall_clearance``)."""
        if getattr(self, "_wall_side", None) is None:
            ref = self.ref
            xy = np.c_[ref.x, ref.y]
            nrm = np.c_[-np.sin(ref.psi), np.cos(ref.psi)]  # left normal (e_y > 0 is left of the line)
            left = self.geo.ray_wall_distance(xy, nrm, cap)
            right = self.geo.ray_wall_distance(xy, -nrm, cap)
            s_ext = np.r_[ref.s, ref.length]
            self._wall_side = (s_ext, np.r_[left, left[0]], np.r_[right, right[0]])
        return self._wall_side

    def plan(self, a_lat, v_cap=None, friction_ellipse=False):
        sp_ = self.cfg["speed_plan"]
        v_cap = sp_["v_cap"] if v_cap is None else v_cap
        fe = bool(friction_ellipse)
        if (a_lat, v_cap, fe) not in self._plans:
            self._plans[(a_lat, v_cap, fe)] = speed_plan(self.ref, a_lat, v_cap, sp_["a_acc"], sp_["a_dec"],
                                                         friction_ellipse=fe)
        return self._plans[(a_lat, v_cap, fe)]
