"""
Bounce-Anchored Speed: ball speed from one calibrated camera.

A single camera cannot measure depth, but the bounce can: at that instant the ball is on the
ground. The pre-bounce flight is fitted in 3D (gravity and air drag) to the tracked image
positions, with the ball constrained to touch the ground at the bounce.

The speed reported is the speed at the first tracked ball position after release. It is an
estimate: it has not been validated against a radar gun, and it depends directly on the
calibration, on the true pitch length being 20.12 m and on the real capture frame rate.
No assumed speed, prior or random factor enters the calculation.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import least_squares

GRAVITY = np.array([0.0, 0.0, -9.80665])
BALL_RADIUS_M = 0.036
DRAG_PER_METRE = 0.0075      # 0.5 * air density * Cd * area / mass for a cricket ball
MAX_SOLVER_EVALUATIONS = 400


@dataclass
class BounceSpeedResult:
    success: bool
    reason: str
    speed_kmh: Optional[float] = None
    uncertainty_kmh: Optional[float] = None
    release_position_m: Optional[Tuple[float, float, float]] = None
    velocity_m_s: Optional[Tuple[float, float, float]] = None
    bounce_position_m: Optional[Tuple[float, float, float]] = None
    release_frame: Optional[int] = None
    release_time_sec: Optional[float] = None
    bounce_frame: Optional[int] = None
    rmse_px: Optional[float] = None
    points_used: int = 0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def find_bounce_index(v: Sequence[float], min_rise_px: float) -> Optional[int]:
    """
    Index of the lowest image position before the ball first rises again (the bounce, seen from
    behind the bowler). None if the ball is never seen rising.
    """
    v = np.asarray(v, dtype=float)
    lowest = 0
    for i in range(1, len(v)):
        if v[i] > v[lowest]:
            lowest = i
        elif v[lowest] - v[i] >= min_rise_px and i - lowest >= 2:
            return lowest
    return None


# Chi-square (1 degree of freedom, 95%): how much worse a fit may be and still be compatible
_LIKELIHOOD_THRESHOLD = 3.84
_MIN_IMAGE_NOISE_PX = 1.0   # detector box centres are not more precise than this


@dataclass
class BounceLocation:
    n_before: int                    # samples belonging to the falling side
    time: float                      # best transition time
    candidates: List[Dict[str, Any]]  # one entry per sample interval examined
    ambiguous: bool                  # another interval explains the data comparably well
    plausible_times: Tuple[float, float]  # range of transition times compatible with the data


def _continuous_fit(t: np.ndarray, v: np.ndarray, tau: float) -> Optional[float]:
    """
    Squared error of two straight image paths that meet at time tau (falling before, rising
    after). None if the fitted slopes do not describe a bounce.
    """
    design = np.column_stack([np.ones_like(t), np.minimum(t - tau, 0.0), np.maximum(t - tau, 0.0)])
    coef = np.linalg.lstsq(design, v, rcond=None)[0]
    if not (coef[1] > 0.0 > coef[2]):
        return None
    return float(np.sum((design @ coef - v) ** 2))


def locate_bounce(
    times: np.ndarray, v: np.ndarray, lowest: int, window: int = 6, min_after: int = 3, steps: int = 201
) -> Optional[BounceLocation]:
    """
    Sub-frame bounce from the image path. The lowest detected position may lie just before or
    just after the bounce, so both neighbouring sample intervals are examined. In each one the
    transition time is constrained to the interval while a continuous two-segment path is fitted,
    and all fits use the same samples, so their errors are comparable.
    """
    common = slice(max(0, lowest - window), lowest + 1 + window)
    t, y = times[common], v[common]
    fits = []   # (error, n_before, tau)
    candidates = []
    for n_before in (lowest, lowest + 1):
        if n_before < 3 or len(times) - n_before < min_after:
            continue
        lo, hi = float(times[n_before - 1]), float(times[n_before])
        here = [(e, n_before, float(tau)) for tau in np.linspace(lo, hi, steps)
                if (e := _continuous_fit(t, y, float(tau))) is not None]
        if not here:
            continue
        best = min(here)
        fits += here
        candidates.append({"n_before": n_before, "interval_sec": [lo, hi], "time_sec": best[2],
                           "squared_error_px2": round(best[0], 3)})
    if not fits:
        return None
    error, n_before, tau = min(fits)
    variance = max(error / max(len(t) - 4, 1), _MIN_IMAGE_NOISE_PX ** 2)
    limit = error + _LIKELIHOOD_THRESHOLD * variance
    plausible = [f for f in fits if f[0] <= limit]
    # The shared end point of the two intervals belongs to both and is not a second explanation
    shared = float(times[lowest])
    ambiguous = any(f[1] != n_before and abs(f[2] - shared) > 1e-9 for f in plausible)
    return BounceLocation(n_before, tau, candidates, ambiguous,
                          (min(f[2] for f in plausible), max(f[2] for f in plausible)))


def simulate(start: np.ndarray, velocity: np.ndarray, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Positions and velocities at the given times (seconds after release, ascending)."""
    x, v, now = start.astype(float), velocity.astype(float), 0.0
    xs, vs = [], []
    for t in times:
        while now < t - 1e-9:
            dt = min(0.004, t - now)
            a = GRAVITY - DRAG_PER_METRE * np.linalg.norm(v) * v
            x = x + v * dt + 0.5 * a * dt * dt
            v = v + a * dt
            now += dt
        xs.append(x.copy())
        vs.append(v.copy())
    return np.array(xs), np.array(vs)


def _fit_diagnostics(used: List[Any], t: np.ndarray, start: np.ndarray, velocity: np.ndarray,
                     bounce_t: float, t0: float) -> Dict[str, Any]:
    """Audit data describing a fit; it does not take part in the speed calculation."""
    frames = [o.frame_index for o in used]
    positions, _ = simulate(start, velocity, t)
    path, _ = simulate(start, velocity, np.linspace(0.0, max(bounce_t, 0.0), 60))
    return {
        "used_frames": frames,
        "missing_frames": sorted(set(range(frames[0], frames[-1] + 1)) - set(frames)),
        "max_consecutive_missing_frames": max((b - a - 1 for a, b in zip(frames, frames[1:])), default=0),
        "fitted_bounce_time_sec": round(t0 + bounce_t, 5),
        "flight_path_to_bounce_m": round(float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))), 3),
        "fitted_points": [
            {"frame_index": o.frame_index, "timestamp_sec": round(o.timestamp_sec, 5),
             "position_xyz_m": [round(float(c), 3) for c in p]}
            for o, p in zip(used, positions)
        ],
        "drag_per_metre": DRAG_PER_METRE,
    }


def _fit(camera: Any, t: np.ndarray, uv: np.ndarray, bounce_t: float, dt: float, sigma_px: float,
         bounds: Tuple[float, float]):
    """bounds: earliest and latest possible bounce time (last falling and first rising sample)."""
    def residuals(p):
        tb = p[6]
        xs, _ = simulate(p[:3], p[3:6], t)
        image = np.array([camera.project_point(x) for x in xs])
        ground, _ = simulate(p[:3], p[3:6], np.array([tb]))
        return np.concatenate([
            (image - uv).ravel() / sigma_px,
            [(ground[0, 2] - BALL_RADIUS_M) / 0.02, (tb - bounce_t) / (0.5 * dt)],
        ])

    lower, upper = np.full(7, -np.inf), np.full(7, np.inf)
    lower[6], upper[6] = bounds[0], max(bounds[1], bounds[0] + 1e-6)
    guess = min(max(bounce_t, lower[6]), upper[6])
    return least_squares(
        residuals, [0.0, 1.0, 2.0, 0.0, 25.0, -1.0, guess], loss="soft_l1", bounds=(lower, upper),
        x_scale=[0.5, 1.0, 0.5, 2.0, 5.0, 2.0, dt], max_nfev=MAX_SOLVER_EVALUATIONS,
    )


def _solver_record(sol: Any) -> Dict[str, Any]:
    return {"converged": bool(sol.success), "status": int(sol.status), "message": str(sol.message),
            "evaluations": int(sol.nfev), "cost": float(sol.cost), "optimality": float(sol.optimality)}


def solver_failure(sol: Any) -> Optional[str]:
    """Reason why a least-squares result cannot be used, else None."""
    if not (np.all(np.isfinite(sol.x)) and np.all(np.isfinite(sol.fun)) and np.isfinite(sol.cost)):
        return "non-finite solver result"
    if not sol.success:
        return "solver did not converge"
    return None


def physical_failure(start: np.ndarray, velocity: np.ndarray, bounce: np.ndarray) -> Optional[str]:
    """Reason why a fitted flight cannot be a delivery, else None."""
    if not (np.all(np.isfinite(start)) and np.all(np.isfinite(velocity)) and np.all(np.isfinite(bounce))):
        return "Fitted flight contains non-finite values."
    speed = float(np.linalg.norm(velocity) * 3.6)
    if not 40.0 <= speed <= 170.0 or velocity[1] <= 0:
        return f"Fitted flight is not physically plausible ({speed:.0f} km/h)."
    if not (-3.5 <= start[1] <= 5.0 and 0.8 <= start[2] <= 3.3 and abs(start[0]) <= 2.5):
        return "Fitted release position is not at a bowler's release point."
    if not (1.0 <= bounce[1] <= 22.0 and abs(bounce[0]) <= 2.5):
        return "Fitted bounce is not on the pitch."
    return None


def estimate_bounce_speed(
    track: List[Any],
    camera: Any,
    frame_long_side: float,
    perturbed_camera: Optional[Callable[[np.random.Generator], Any]] = None,
    min_points: int = 6,
    max_rmse_ratio: float = 0.0030,
    uncertainty_samples: int = 24,
    max_uncertainty_kmh: float = 15.0,
    min_valid_trials: int = 10,
    min_valid_trial_share: float = 0.75,
) -> BounceSpeedResult:
    """
    track: ball observations (frame_index, timestamp_sec, center), ascending, from a real
    calibration camera. perturbed_camera(rng) returns a camera re-solved with measurement noise.
    """
    if len(track) < min_points:
        return BounceSpeedResult(False, f"Only {len(track)} ball positions (need {min_points}).")
    uv = np.array([o.center for o in track], dtype=float)
    times = np.array([o.timestamp_sec for o in track], dtype=float)
    k = find_bounce_index(uv[:, 1], 0.002 * frame_long_side)
    if k is None:
        return BounceSpeedResult(False, "No bounce is visible in the ball track.")
    located = locate_bounce(times, uv[:, 1], k)
    if located is None:
        return BounceSpeedResult(False, "The bounce cannot be located: too little of the rising path was seen.")
    n, image_bounce_time = located.n_before, located.time
    if n < min_points:
        return BounceSpeedResult(False, f"Only {n} ball positions before the bounce (need {min_points}).")

    t = times[:n] - times[0]
    first_after_time = float(times[n])
    if first_after_time - times[n - 1] > 0.07:
        return BounceSpeedResult(False, "No ball detection close enough to the bounce.")
    if t[-1] < 0.12:
        return BounceSpeedResult(False, "The flight seen before the bounce is too short.")
    # Frame interval of the video, from the observations' own frame numbers
    frames_all = np.array([o.frame_index for o in track], dtype=float)
    dt = float(np.median(np.diff(times) / np.diff(frames_all)))
    sigma = 0.0016 * frame_long_side

    def fit_split(n_split: int, bounce_time: float):
        """Fits the flight with n_split samples before the bounce; drops in-hand leading points."""
        first = 0
        while True:
            t = times[first:n_split] - times[first]
            window = (float(t[-1]), float(times[n_split]) - float(times[first]))
            sol = _fit(camera, t, uv[first:n_split], bounce_time - float(times[first]), dt, sigma, window)
            if solver_failure(sol):
                return sol, first, t, window, None, float("nan")
            xs, _ = simulate(sol.x[:3], sol.x[3:6], t)
            errors = np.linalg.norm(
                np.array([camera.project_point(x) for x in xs]) - uv[first:n_split], axis=1)
            # The earliest detections can show the ball still in the hand. Such a point does not
            # fit the free flight and is dropped (at most two, and only when it stands out clearly).
            if first < 2 and n_split - first > min_points and errors[0] > 2.5 * max(np.median(errors), 1e-6):
                first += 1
                continue
            return sol, first, t, window, errors, float(np.sqrt(np.mean(errors ** 2)))

    bounce_location = {
        "ambiguous": located.ambiguous,
        "plausible_time_range_sec": [round(v, 5) for v in located.plausible_times],
        "selected_samples_before_bounce": n,
        "candidates": located.candidates,
        "method": "continuous two-segment image fit with the transition constrained to each sample interval",
    }
    sol, first, t, window, errors, rmse = fit_split(n, image_bounce_time)
    failure = solver_failure(sol)
    if failure:
        return BounceSpeedResult(False, f"Flight fit unusable: {failure}.",
                                 details={"solver": _solver_record(sol), "bounce_location": bounce_location})
    start, velocity, tb = sol.x[:3], sol.x[3:6], float(sol.x[6])

    # A competing bounce interval is fitted too; the evidence cannot choose between them
    alternative_speeds: List[float] = []
    if located.ambiguous:
        for candidate in located.candidates:
            k_alt = candidate["n_before"]
            if k_alt == n or k_alt < min_points:
                continue
            alt = fit_split(k_alt, candidate["time_sec"])
            usable = (solver_failure(alt[0]) is None
                      and alt[5] <= max_rmse_ratio * frame_long_side)
            if usable:
                alternative_speeds.append(float(np.linalg.norm(alt[0].x[3:6]) * 3.6))
                candidate["fitted_speed_kmh"] = round(alternative_speeds[-1], 1)
    first_after_frame, last_before_frame = track[n].frame_index, track[n - 1].frame_index
    uv, times, n = uv[first:], times[first:], n - first
    track = track[first:]
    bounce_frame_exact = track[0].frame_index + (times[0] + tb - times[0]) / dt
    bounce, _ = simulate(start, velocity, np.array([tb]))
    bounce = bounce[0]
    speed = float(np.linalg.norm(velocity) * 3.6)

    def result(success: bool, reason: str, uncertainty: Optional[float] = None) -> BounceSpeedResult:
        return BounceSpeedResult(
            success, reason,
            speed_kmh=round(speed, 1) if success else None,
            uncertainty_kmh=uncertainty,
            release_position_m=tuple(round(float(c), 3) for c in start),
            velocity_m_s=tuple(round(float(c), 3) for c in velocity) if success else None,
            bounce_position_m=tuple(round(float(c), 3) for c in bounce),
            release_frame=track[0].frame_index,
            release_time_sec=float(times[0]),
            bounce_frame=int(round(bounce_frame_exact)),
            rmse_px=round(rmse, 2),
            points_used=n,
            details={
                "leading_points_dropped_as_not_in_free_flight": first,
                "solver": _solver_record(sol),
                "bounce_location": bounce_location,
                "bounce_frame_exact": round(float(bounce_frame_exact), 2),
                "last_frame_before_bounce": last_before_frame,
                "first_frame_after_bounce": first_after_frame,
                "frames_missing_around_bounce": first_after_frame - last_before_frame - 1,
                **_fit_diagnostics(track[:n], t, start, velocity, tb, float(times[0])),
            },
        )

    if rmse > max_rmse_ratio * frame_long_side:
        return result(False, f"3D fit error {rmse:.1f}px is too high.")
    problem = physical_failure(start, velocity, bounce)
    if problem:
        return result(False, problem)

    # Uncertainty: repeat the fit with noise on ball positions, bounce time and calibration
    rng = np.random.default_rng(0)
    noise = max(rmse / np.sqrt(2.0), 0.0008 * frame_long_side)
    speeds: List[float] = []
    failed: List[Dict[str, Any]] = []
    for trial in range(uncertainty_samples):
        noisy = uv[:n] + rng.normal(0.0, noise, (n, 2))
        guess = image_bounce_time - float(times[0]) + rng.uniform(-0.5, 0.5) * dt
        try:
            cam = perturbed_camera(rng) if perturbed_camera else camera
            s = _fit(cam, t, noisy, guess, dt, sigma, window)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            failed.append({"trial": trial, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        reason = solver_failure(s)
        if reason is None:
            ground, _ = simulate(s.x[:3], s.x[3:6], np.array([float(s.x[6])]))
            reason = physical_failure(s.x[:3], s.x[3:6], ground[0])
        if reason is not None:
            failed.append({"trial": trial, "reason": reason, "status": int(s.status), "evaluations": int(s.nfev)})
            continue
        speeds.append(float(np.linalg.norm(s.x[3:6]) * 3.6))

    required = max(min(min_valid_trials, uncertainty_samples),
                   int(np.ceil(min_valid_trial_share * uncertainty_samples)))
    trials = {"requested": uncertainty_samples, "valid": len(speeds), "required_valid": required,
              "failed": failed}
    if len(speeds) < required:
        res = result(False, f"Speed uncertainty could not be established: only {len(speeds)} of "
                            f"{uncertainty_samples} trial fits were valid (need {required}).")
        res.details["uncertainty_trials"] = trials
        return res
    spread = float(np.percentile(np.abs(np.array(speeds) - speed), 90))
    ambiguity = max((abs(a - speed) for a in alternative_speeds), default=0.0)
    uncertainty = round(max(spread, ambiguity), 1)
    if uncertainty > max_uncertainty_kmh:
        res = result(False, f"Speed uncertainty +-{uncertainty:.1f} km/h is too high.")
        res.details["uncertainty_trials"] = trials
        return res
    ok = result(True, "Bounce-anchored 3D fit.", uncertainty)
    ok.details["uncertainty_trials"] = trials
    ok.details["uncertainty"] = {
        "method": "larger of: 90th percentile of |perturbed speed - nominal speed| over valid repeated "
                  "fits, and the difference to a competing bounce interval",
        "is_statistical_confidence_interval": False,
        "samples": uncertainty_samples,
        "valid_samples": len(speeds),
        "random_seed": 0,
        "perturbed_speed_range_kmh": [round(min(speeds), 1), round(max(speeds), 1)],
        "perturbation_spread_kmh": round(spread, 1),
        "bounce_ambiguity_kmh": round(ambiguity, 1),
        "ball_position_noise_px": round(float(noise), 2),
        "bounce_time_jitter_frames": 0.5,
        "calibration_perturbed": perturbed_camera is not None,
        "not_covered": ["point selection", "focal length model", "principal point and lens distortion",
                        "camera roll", "ground flatness", "true wicket-to-wicket distance", "drag coefficient"],
    }
    return ok
