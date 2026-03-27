# -*- coding: utf-8 -*-
"""
train_sb3_ppo_pyfrac_v1_fixed_notb.py

Like train_sb3_ppo_pyfrac_v1_fixed.py, but does NOT require TensorBoard.

If you later want TensorBoard:
  pip install tensorboard
then set USE_TENSORBOARD = True below.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # 允许重复加载 iomp（workaround）
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

from pyfrac_env_v3 import PyFracEnv, PyFracEnvConfig

# -------------------------
# Toggle TensorBoard logging
# -------------------------
USE_TENSORBOARD = False  # set True after installing tensorboard


def make_env():
    # simulate parameters; Stage A: FAST, deterministic
    cfg = PyFracEnvConfig(
        Lx=5.0, Ly=5.0,
        nx=51, ny=51,              # simple and coarse mesh for speed (test)
        t_final=600.0,             # 10 min (for test)
        pause_dt=30.0,

        q0=2.0e-6, q_min=1e-10, q_max=5e-5,
        target_r=1.2,              # easier target for early learning
        max_exceed_frac=0.20,
        action_decades=0.20,

        # make init radius resolvable on coarse mesh
        R_fr=0.8,
        netp_init=0.2e6,

        # disable random rock at this stage
        random_rock={"enabled": False},
    )

    out_root = Path(__file__).resolve().parent / "runs_sb3"
    return PyFracEnv(cfg=cfg, out_root=out_root)


if __name__ == "__main__":
    env = DummyVecEnv([make_env])

    tb_log = None
    if USE_TENSORBOARD:
        # requires: pip install tensorboard
        log_dir = Path(__file__).resolve().parent / "tb_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        tb_log = str(log_dir)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log=tb_log,  # None -> no tensorboard required
        n_steps=64,
        batch_size=64,
        gamma=0.99,
        learning_rate=3e-4,
        ent_coef=0.0,
        clip_range=0.2, # train parameters 
    )

    ckpt = CheckpointCallback(
        save_freq=2_000,
        save_path=str(Path(__file__).resolve().parent / "checkpoints"),
        name_prefix="ppo_pyfrac",
    )

    model.learn(total_timesteps=2_000, callback=ckpt) 

    out_path = Path(__file__).resolve().parent / "ppo_pyfrac_final.zip"
    model.save(str(out_path))
    print(f"Saved: {out_path}")
