"""
SmartFoot AI - 3D ballistic + net-motion evidence (complements goal_detector.py).

    python goal_analysis_3d.py

Needs goal_detector.py and ball_tracking_result.csv in the same folder.
Outputs: goal_diagnostic.mp4, goal_evidence.json
"""

import json

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import goal_detector as gd

KICK_FRAME, FLIGHT_END = 199, 232    # one free flight: kick -> before the bounce
W3, H3, BALL = 7.32, 2.44, 0.11      # goal width, height, ball radius (m)
N_SAMPLES = 150
OUT_VIDEO, OUT_JSON = "goal_diagnostic.mp4", "goal_evidence.json"

# World: X from left post to right (near) post, Y into the goal, Z up.
WORLD = np.float64([[0, 0, 0], [W3, 0, 0], [0, 0, H3], [W3, 0, H3],
                    [W3 + 5.5, -5.5, 0], [W3 + 16.5, -16.5, 0]])
# Same landmarks in REF_FRAME pixels (6-yard and penalty-area corners last)
PIXELS = np.float64([gd.LEFT_BASE, gd.RIGHT_BASE, gd.LEFT_TOP, gd.RIGHT_TOP,
                     (185, 228), (229, 361)])


# ============ Camera calibration ============
def project(cam, pts):
    f, cx, rv, tv = cam[0], cam[1], cam[2:5], cam[5:8]
    pc = pts @ cv2.Rodrigues(rv)[0].T + tv
    z = np.maximum(pc[:, 2], 0.1)
    return np.c_[f * pc[:, 0] / z + cx, f * pc[:, 1] / z + 213.0]


def calibrate(pixels, guess=None):
    res = lambda c: (project(c, WORLD) - pixels).ravel()
    starts = [guess] if guess is not None else []
    if guess is None:
        for f in (300, 500, 800, 1200):
            K = np.float64([[f, 0, 120], [0, f, 213], [0, 0, 1]])
            ok, rv, tv = cv2.solvePnP(WORLD, pixels, K, None,
                                      flags=cv2.SOLVEPNP_EPNP)
            if ok:
                starts.append(np.r_[f, 120, rv.ravel(), tv.ravel()])
    best = min((least_squares(res, s, x_scale="jac", max_nfev=200)
                for s in starts), key=lambda r: r.cost)
    rmse = float(np.sqrt(2 * best.cost / len(pixels)))
    return best.x, rmse


# ============ Ballistic model ============
def simulate(params, drag, duration=2.5, dt=0.02):
    # plain floats: many times faster than small numpy arrays in a loop
    x, y, z, vx, vy, vz = map(float, params)
    path = [(x, y, z)]
    for _ in range(int(duration / dt)):
        k = drag * (vx * vx + vy * vy + vz * vz) ** 0.5
        ax, ay, az = -k * vx, -k * vy, -k * vz - 9.81
        x += vx * dt + 0.5 * ax * dt * dt
        y += vy * dt + 0.5 * ay * dt * dt
        z += vz * dt + 0.5 * az * dt * dt
        vx += ax * dt
        vy += ay * dt
        vz += az * dt
        path.append((x, y, z))
    return np.arange(len(path)) * dt, np.array(path)


def positions(params, drag, times):
    t, path = simulate(params, drag, times.max() + 0.02)
    return np.c_[[np.interp(times, t, path[:, i]) for i in range(3)]].T


def fit_flight(cam, times, uv, drag, guess=None):
    def res(q):
        r = (project(cam, positions(q, drag, times)) - uv).ravel()
        return np.r_[r, (q[2] - BALL) / 0.1]       # ball on ground at kick
    starts = [guess] if guess is not None else [
        np.r_[x, y, BALL, -x / 2, -y / 1.3, 9.0]
        for x in (0, 6, 12) for y in (-12, -20, -30)]
    best = min((least_squares(res, s, x_scale="jac", max_nfev=60)
                for s in starts), key=lambda r: r.cost)
    rmse = float(np.sqrt(np.mean(res(best.x)[:-1] ** 2) * 2))
    return best.x, rmse


def crossing(params, drag):
    """(X, Z) where the ball centre crosses the goal-line plane, or None."""
    _, path = simulate(params, drag)
    for a, b in zip(path, path[1:]):
        if a[1] < 0 <= b[1]:
            s = -a[1] / (b[1] - a[1])
            c = a + s * (b - a)
            return c[0], c[2]
        if b[2] < 0:            # lands before reaching the line
            return None
    return None


def trajectory_evidence(times, uv):
    cam, cam_rmse = calibrate(PIXELS)
    out = {"calibration_rmse_px": round(cam_rmse, 2)}
    if cam_rmse > 4 or len(times) < 8:
        out["status"] = "unusable"
        return out, cam, None, []
    best, rmse = fit_flight(cam, times, uv, 0.013)
    out["flight_rmse_px"] = round(rmse, 2)

    rng = np.random.default_rng(0)
    hits, inside, outside = [], 0, 0
    for i in range(N_SAMPLES):       # propagate pixel + calibration errors
        if i % 25 == 0:
            print(f"3D analysis: {i}/{N_SAMPLES} (do not press Ctrl+C)", flush=True)
        c, _ = calibrate(PIXELS + rng.normal(0, 1.5, PIXELS.shape), cam)
        drag = rng.uniform(0.006, 0.022)
        q, _ = fit_flight(c, times, uv + rng.normal(0, 1.5, uv.shape), drag, best)
        hit = crossing(q, drag)
        if hit is None:
            continue
        x, z = hit
        hits.append((float(x), float(z)))
        inside += 0.3 < x < W3 - 0.3 and z < H3 - 0.3
        outside += x < -0.5 or x > W3 + 0.5 or z > H3 + 0.5
    out["p_clearly_inside"] = round(inside / N_SAMPLES, 2)
    out["p_clearly_outside"] = round(outside / N_SAMPLES, 2)
    if hits:
        lo, med, hi = np.percentile(hits, [5, 50, 95], axis=0)
        out["crossing_x_m_5_50_95"] = [round(float(v), 2) for v in (lo[0], med[0], hi[0])]
        out["crossing_z_m_5_50_95"] = [round(float(v), 2) for v in (lo[1], med[1], hi[1])]
    out["status"] = "ok" if rmse <= 3 else "poor_fit"
    return out, cam, best, hits


# ============ Net motion ============
def net_motion(frames, to_ref, balls, fps):
    """Change in the side net relative to the crowd just beyond it."""
    shape = next(iter(frames.values())).shape
    size = (shape[1], shape[0])
    net = np.zeros(shape, np.uint8)
    cv2.fillPoly(net, [np.int32(gd.SIDE_NET)], 255)
    control = cv2.subtract(np.roll(cv2.dilate(net, None, iterations=3), -35, 0), net)
    warped = {f: cv2.GaussianBlur(cv2.warpPerspective(frames[f], to_ref[f], size),
                                  (3, 3), 0) for f in to_ref}
    # pixels that really exist in each frame (warping fills the rest with black)
    ones = np.full(shape, 255, np.uint8)
    valid = {f: cv2.erode(cv2.warpPerspective(ones, to_ref[f], size),
                          None, iterations=3) for f in to_ref}
    score = {}
    for f in sorted(warped):
        if f - 1 not in warped:
            continue
        diff = cv2.absdiff(warped[f], warped[f - 1]).astype(float)
        keep = net.copy()
        for g in (f, f - 1):                     # hide the ball itself
            if g in balls:
                cv2.circle(keep, tuple(int(v) for v in balls[g]), 9, 0, -1)
        seen = cv2.bitwise_and(valid[f], valid[f - 1])
        region = (keep > 0) & (seen > 0)
        around = (control > 0) & (seen > 0)
        if region.sum() < 0.6 * (net > 0).sum() or around.sum() < 100:
            continue                             # side net not in view
        score[f] = diff[region].mean() / (diff[around].mean() + 1.0)

    base = [v for f, v in score.items() if FLIGHT_END - 50 <= f < FLIGHT_END - 5]
    after = [f for f in sorted(score) if f >= FLIGHT_END - 3]
    if len(base) < 15 or len(after) < 4:
        return {"status": "not_enough_frames"}, score
    threshold = float(np.mean(base) + 4 * np.std(base))
    spike = any(score[a] > threshold and score[b] > threshold
                for a, b in zip(after, after[1:]))
    return {"status": "ok", "threshold": round(threshold, 2),
            "peak_after": round(float(max(score[f] for f in after)), 2),
            "motion_detected": bool(spike),
            "frames_after_impact": len(after)}, score


def decide(traj, net):
    if traj.get("status") != "ok":
        return "UNCERTAIN", "3D fit is not reliable enough."
    if traj["p_clearly_inside"] >= 0.95 and net.get("motion_detected"):
        return "GOAL", "Fitted flight enters the goal and the net moved (inferred)."
    if traj["p_clearly_inside"] >= 0.95:
        return "UNCERTAIN", "Flight points inside the goal (probable), no net confirmation."
    if traj["p_clearly_outside"] >= 0.95:
        return "MISS", "Fitted flight passes clearly outside the frame (inferred)."
    return "UNCERTAIN", "Depth uncertainty spans both inside and outside."


# ============ Diagnostic video ============
def top_panel(height, hits, evidence, verdict, score, f):
    img = np.zeros((height, 420, 3), np.uint8)
    def text(s, y, color=(255, 255, 255)):
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    pt = lambda x, z: (int(110 + x * 27), int(230 - z * 27))
    text("Goal plane seen from the pitch (3D estimate)", 20)
    cv2.rectangle(img, pt(0, H3), pt(W3, 0), (255, 255, 255), 2)
    for x, z in hits:
        cv2.circle(img, pt(x, z), 2, (0, 200, 255), -1)
    t = evidence["trajectory"]
    text(f"inside {t.get('p_clearly_inside')}  outside {t.get('p_clearly_outside')}", 260)
    text(f"calib {t.get('calibration_rmse_px')} px  flight {t.get('flight_rmse_px')} px", 282)
    text("Side-net motion (red = threshold)", 320)
    frames = sorted(k for k in score if k <= f)[-100:]
    top = max([3.0] + list(score.values()))
    y = lambda v: int(460 - 120 * v / top)
    for i, (a, b) in enumerate(zip(frames, frames[1:])):
        cv2.line(img, (10 + 4 * i, y(score[a])), (14 + 4 * i, y(score[b])),
                 (0, 255, 0), 1)
    if "threshold" in evidence["net"]:
        cv2.line(img, (10, y(evidence["net"]["threshold"])),
                 (410, y(evidence["net"]["threshold"])), (0, 0, 255), 1)
    text(f"Frame {f}   t={(f - 1) / 25:.2f}s", 500)
    if f >= FLIGHT_END:
        text(verdict, 530, (0, 255, 255))
    return img


def main():
    frames, fps = gd.read_gray(gd.VIDEO_PATH)
    to_ref = gd.register(frames, gd.REF_FRAME)
    df = pd.read_csv(gd.CSV_PATH)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")

    balls, times, uv = {}, [], []
    for r in df.itertuples():
        f = int(r.frame)
        if f not in to_ref or r.status != "DETECTED":
            continue
        p = gd.warp(to_ref[f], [(r.x, r.y)])[0]
        balls[f] = p
        if KICK_FRAME <= f <= FLIGHT_END and r.confidence >= gd.MIN_CONF:
            times.append((f - KICK_FRAME) / fps)
            uv.append(p)

    traj, cam, best, hits = trajectory_evidence(np.array(times), np.array(uv))
    net, score = net_motion(frames, to_ref, balls, fps)
    verdict, reason = decide(traj, net)
    evidence = {"verdict": verdict, "reason": reason,
                "video_duration_s": round(len(frames) / fps, 2),
                "flight_detections": len(times), "trajectory": traj, "net": net}
    with open(OUT_JSON, "w", encoding="utf-8") as file:
        json.dump(evidence, file, indent=2)

    curve = None
    if best is not None:
        curve = project(cam, positions(best, 0.013, np.arange(0, 1.45, 0.04)))
    cap = cv2.VideoCapture(gd.VIDEO_PATH)
    out, f = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        if f in to_ref:
            back = np.linalg.inv(to_ref[f])
            gd.draw_goal(frame, back)
            if curve is not None and f >= KICK_FRAME:
                cv2.polylines(frame, [np.int32(gd.warp(back, curve))], False,
                              (255, 255, 0), 1)
            if f in balls:
                p = gd.warp(back, [balls[f]])[0]
                cv2.circle(frame, (int(p[0]), int(p[1])), 5, (0, 255, 0), 1)
        big = cv2.resize(frame, None, fx=2, fy=2)
        image = np.hstack([big, top_panel(big.shape[0], hits, evidence,
                                          verdict, score, f)])
        if out is None:
            out = cv2.VideoWriter(OUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"),
                                  fps, (image.shape[1], image.shape[0]))
            if not out.isOpened():
                raise SystemExit("VideoWriter failed.")
        out.write(image)
    cap.release()
    out.release()
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()