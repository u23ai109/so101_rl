"""Build reproducible goal pools from the validated SO-101 tabletop model.
Run from the repository root: python -m scripts.analyse_workspace
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from envs.kinematics import SO101Kinematics

ROOT = Path(__file__).resolve().parents[1]


def voxel_groups(points, size):
    keys = np.floor(points / size).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(unique))
    offsets = np.concatenate(([0], np.cumsum(counts)))
    return unique, inverse, order, offsets


def balanced_indices(points, size, n, rng):
    """Draw distinct rows, cycling randomly over occupied voxels."""
    _, _, order, offsets = voxel_groups(points, size)
    groups = [rng.permutation(order[a:b]).tolist() for a, b in zip(offsets[:-1], offsets[1:])]
    selected = []
    active = np.arange(len(groups))
    while len(selected) < n and len(active):
        active = rng.permutation(active)
        for g in active:
            selected.append(groups[g].pop())
            if len(selected) == n:
                break
        active = np.asarray([g for g in active if groups[g]], dtype=int)
    return np.asarray(selected, dtype=np.int64)


# --- POSE AND CONTACT CHECKS ---
class WorkspaceAudit:
    def __init__(self):
        self.fk = SO101Kinematics()
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/so101/scene_rl.xml"))
        self.data = mujoco.MjData(self.model)
        self.jids = np.array([self.model.joint(n).id for n in self.fk.joint_names])
        self.aids = np.array([self.model.actuator(n).id for n in self.fk.joint_names])
        self.qids = self.model.jnt_qposadr[self.jids]
        self.gid = self.model.joint("gripper").id
        self.gaid = self.model.actuator("gripper").id
        self.gqid = self.model.jnt_qposadr[self.gid]
        self.low = np.maximum(
            self.model.jnt_range[self.jids, 0], self.model.actuator_ctrlrange[self.aids, 0]
        )
        self.high = np.minimum(
            self.model.jnt_range[self.jids, 1], self.model.actuator_ctrlrange[self.aids, 1]
        )
        self.home = np.clip(np.zeros(5), self.low, self.high)
        self.gripper = float(
            np.clip(
                0.0,
                max(self.model.jnt_range[self.gid, 0], self.model.actuator_ctrlrange[self.gaid, 0]),
                min(self.model.jnt_range[self.gid, 1], self.model.actuator_ctrlrange[self.gaid, 1]),
            )
        )
        self.base = self.model.site("baseframe").id
        self.tip = self.model.site("ee_tip").id
        self.table = self.model.geom("table").id
        mujoco.mj_resetData(self.model, self.data)
        self.set_pose(self.home)
        if self.data.ncon:
            raise RuntimeError("Home is not contact-free")
        self.base_pos = self.data.site_xpos[self.base].copy()
        self.base_rot = self.data.site_xmat[self.base].reshape(3, 3).copy()
        if not np.allclose(self.data.geom_xmat[self.table].reshape(3, 3), np.eye(3)):
            raise RuntimeError("Expected the validated axis-aligned tabletop")
        self.table_z = float(
            self.data.geom_xpos[self.table, 2] + self.model.geom_size[self.table, 2]
        )
        self.verify_fk(self.home, self.fk.forward(self.home))

    def set_pose(self, q):
        self.data.qpos[self.qids] = q
        self.data.qpos[self.gqid] = self.gripper
        self.data.qvel[:] = 0.0
        self.data.ctrl[self.aids] = q
        self.data.ctrl[self.gaid] = self.gripper
        mujoco.mj_forward(self.model, self.data)

    def verify_fk(self, q, p):
        actual = self.base_rot.T @ (self.data.site_xpos[self.tip] - self.base_pos)
        if np.linalg.norm(p - actual) >= 1e-5:
            raise RuntimeError(f"FK/model mismatch at {q}")

    def generate(self, count, seed, min_height):
        rng = np.random.default_rng(seed)
        qs = rng.uniform(self.low, self.high, size=(count, 5))
        points = np.empty((count, 3))
        # 0 = accepted, 1 = detected contact, 2 = below selected tabletop height
        status = np.zeros(count, dtype=np.uint8)
        for i, q in enumerate(qs):
            self.set_pose(q)
            p = self.fk.forward(q)
            points[i] = p
            if i % 1000 == 0:
                self.verify_fk(q, p)
            if self.data.ncon > 0:
                status[i] = 1
            elif (self.base_pos + self.base_rot @ p)[2] < self.table_z + min_height:
                status[i] = 2
            if (i + 1) % 10000 == 0:
                print(f"Seed {seed}: {i + 1}/{count} samples", flush=True)
        return qs, points, status

    def home_path_clear(self, q, step_deg):
        """Check discretized straight joint-space path, not dynamics or all paths."""
        n = max(1, int(np.ceil(np.max(np.abs(q - self.home)) / np.deg2rad(step_deg))))
        for pose in np.linspace(self.home, q, n + 1):
            self.set_pose(pose)
            if self.data.ncon:
                return False
        return True


# --- WORKSPACE STATISTICS ---
def summarize(points, status, voxel_size):
    valid = points[status == 0]
    if not len(valid):
        raise RuntimeError("No valid targets generated")
    return {
        "samples": len(points),
        "valid": len(valid),
        "contact_rejected": int(np.sum(status == 1)),
        "height_rejected": int(np.sum(status == 2)),
        "acceptance_rate": float(len(valid) / len(points)),
        "min_xyz_m": valid.min(axis=0).tolist(),
        "max_xyz_m": valid.max(axis=0).tolist(),
        "occupied_voxels": len(voxel_groups(valid, voxel_size)[0]),
        "coverage_by_candidate_count": {
            str(n): len(voxel_groups(points[:n][status[:n] == 0], voxel_size)[0])
            for n in sorted(set(min(k, len(points)) for k in (10000, 50000, len(points))))
        },
    }


def plot_workspace(points, status, eval_points, home, path, seed=7):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, a, b, labels in [(axes[0], 0, 1, ("X", "Y")), (axes[1], 0, 2, ("X", "Z"))]:
        for code, label, color in [
            (1, "Contacting configurations", "#d95f59"),
            (0, "Valid goal witnesses", "#2676b8"),
        ]:
            p = points[status == code]
            if len(p) > 15000:
                p = p[rng.choice(len(p), 15000, replace=False)]
            ax.scatter(p[:, a], p[:, b], s=2, alpha=0.22, c=color, label=label, rasterized=True)
        ax.scatter(
            eval_points[:, a],
            eval_points[:, b],
            s=7,
            c="#14844c",
            alpha=0.55,
            label="Held-out targets",
        )
        ax.scatter(home[a], home[b], s=65, marker="*", c="black", label="Home TCP")
        ax.set(xlabel=f"{labels[0]} (m)", ylabel=f"{labels[1]} (m)", aspect="equal")
        ax.grid(alpha=0.2)
    axes[0].legend(loc="best", markerscale=2, fontsize=8)
    fig.suptitle("SO-101 sampled Cartesian workspace (base frame)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-samples", type=int, default=100_000)
    parser.add_argument("--eval-samples", type=int, default=20_000)
    parser.add_argument("--eval-targets", type=int, default=500)
    parser.add_argument("--path-checks", type=int, default=2000)
    parser.add_argument("--voxel-size", type=float, default=0.02)
    parser.add_argument("--path-step-deg", type=float, default=2.0)
    parser.add_argument("--min-height", type=float, default=0.0)
    args = parser.parse_args()
    if (
        min(args.train_samples, args.eval_samples, args.eval_targets) < 1
        or args.path_checks < 0
        or args.voxel_size <= 0
        or args.path_step_deg <= 0
        or args.min_height < 0
    ):
        parser.error(
            "Sample counts and spacings must be positive; path checks and height nonnegative"
        )

    # --- TRAINING AND EVALUATION POSES ---
    out = ROOT / "results/workspace"
    out.mkdir(parents=True, exist_ok=True)
    audit = WorkspaceAudit()
    train_q, train_p, train_status = audit.generate(args.train_samples, 42, args.min_height)
    eval_q, eval_p, eval_status = audit.generate(args.eval_samples, 2027, args.min_height)
    valid = train_status == 0
    q, p = train_q[valid], train_p[valid]
    if not len(p):
        raise RuntimeError("No valid training goals")
    evq, evp = eval_q[eval_status == 0], eval_p[eval_status == 0]

    # Independent samples; exclude numerical duplicates across train/eval and within eval.
    seen = set(map(tuple, np.round(p, 9)))
    keep = []
    for i, row in enumerate(np.round(evp, 9)):
        key = tuple(row)
        if key not in seen:
            keep.append(i)
            seen.add(key)
    evq, evp = evq[keep], evp[keep]
    if len(evp) < args.eval_targets:
        raise RuntimeError("Too few independent valid evaluation targets; increase --eval-samples")
    ei = balanced_indices(evp, args.voxel_size, args.eval_targets, np.random.default_rng(2028))
    eq, ep = evq[ei], evp[ei]

    # --- STRAIGHT JOINT PATHS FROM HOME ---
    print("Checking sampled straight paths from home...", flush=True)
    ti = balanced_indices(
        p, args.voxel_size, min(args.path_checks, len(p)), np.random.default_rng(43)
    )
    # -1 = unchecked, 0 = sampled path has a contact, 1 = sampled path clear
    path_status = np.full(len(p), -1, dtype=np.int8)
    for i in ti:
        path_status[i] = int(audit.home_path_clear(q[i], args.path_step_deg))
    eval_path_clear = np.array(
        [audit.home_path_clear(v, args.path_step_deg) for v in eq], dtype=bool
    )

    # --- SAVE TARGETS AND CORRESPONDING JOINT ANGLES ---
    keys, inverse, order, offsets = voxel_groups(p, args.voxel_size)
    easy_idx = np.flatnonzero(path_status == 1)
    np.savez_compressed(
        out / "workspace_train.npz",
        q=q,
        tcp=p,
        voxel_keys=keys,
        voxel_id=inverse,
        voxel_order=order,
        voxel_offsets=offsets,
        path_status=path_status,
        easy_indices=easy_idx,
        voxel_size=args.voxel_size,
        gripper_angle=audit.gripper,
    )
    np.savez_compressed(
        out / "workspace_eval.npz",
        q=eq,
        tcp=ep,
        straight_path_clear=eval_path_clear,
        gripper_angle=audit.gripper,
    )
    np.savez_compressed(
        out / "workspace_audit.npz",
        train_q=train_q,
        train_tcp=train_p,
        train_status=train_status,
        eval_q=eval_q,
        eval_tcp=eval_p,
        eval_status=eval_status,
    )

    summary = {
        "config": vars(args),
        "train_seed": 42,
        "eval_candidate_seed": 2027,
        "eval_selection_seed": 2028,
        "path_selection_seed": 43,
        "gripper_angle_rad": audit.gripper,
        "table_top_world_z_m": audit.table_z,
        "home_tcp_m": audit.fk.forward(audit.home).tolist(),
        "train": summarize(train_p, train_status, args.voxel_size),
        "eval_candidates": summarize(eval_p, eval_status, args.voxel_size),
        "train_paths_checked": len(ti),
        "train_sampled_clear_paths": len(easy_idx),
        "eval_targets": len(ep),
        "eval_sampled_clear_paths": int(eval_path_clear.sum()),
        "eval_occupied_voxels": len(voxel_groups(ep, args.voxel_size)[0]),
    }
    (out / "workspace_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_workspace(
        train_p, train_status, ep, audit.fk.forward(audit.home), out / "workspace_plot.png"
    )
    print(json.dumps(summary, indent=2))
    print(f"Workspace outputs saved in {out}")


if __name__ == "__main__":
    main()
