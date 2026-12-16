"""Train the duck to walk with PPO, then record a GIF.

    python train_duck.py               # train (default 600k steps) + record
    python train_duck.py --steps 1e6   # train longer
    python train_duck.py --record-only # just re-record duck.gif from the saved model
    python train_duck.py --big-head    # same, but the duck has a giant silly head
"""
import argparse

import imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from duck_env import SimpleDuckEnv

MODEL = "duck_walker"
STATS = "duck_walker_vecnormalize.pkl"
GIF = "duck.gif"
ENV_KWARGS = {}


def train(steps):
    env = make_vec_env(SimpleDuckEnv, n_envs=8, seed=0, env_kwargs=ENV_KWARGS)
    # VecNormalize rescales observations/rewards to a friendly range for the network
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    model = PPO(
        "MlpPolicy", env,
        n_steps=1024, batch_size=256, n_epochs=10,
        learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
        ent_coef=0.0, clip_range=0.2,
        policy_kwargs=dict(net_arch=[64, 64], log_std_init=-0.5),
        verbose=1, seed=0,
    )
    model.learn(total_timesteps=int(steps))
    model.save(MODEL)
    env.save(STATS)


def record(path=None, seconds=15):
    path = path or GIF
    model = PPO.load(MODEL)
    stats = VecNormalize.load(STATS, make_vec_env(SimpleDuckEnv, n_envs=1, env_kwargs=ENV_KWARGS))
    env = SimpleDuckEnv(render=True, **ENV_KWARGS)
    obs, _ = env.reset(seed=123)
    frames, total, steps = [], 0.0, 0
    for _ in range(seconds * 30):
        norm_obs = stats.normalize_obs(obs[None])[0]
        action, _ = model.predict(norm_obs, deterministic=True)
        obs, reward, done, truncated, _ = env.step(action)
        total += reward
        steps += 1
        frames.append(env.render())
        if done or truncated:
            break
    env.close()
    dist = env.body.position.x - 100
    print(f"steps={steps} fell={done} distance={dist:.0f}px "
          f"avg speed={dist / (steps / 30):.1f}px/s return={total:.1f}")
    imageio.mimsave(path, frames[::2], fps=15, loop=0)
    print("Saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=float, default=600_000)
    p.add_argument("--record-only", action="store_true")
    p.add_argument("--big-head", action="store_true", help="silly duck with a giant head")
    a = p.parse_args()
    if a.big_head:
        ENV_KWARGS = {"big_head": True}
        MODEL, STATS, GIF = "duck_bighead", "duck_bighead_vecnormalize.pkl", "duck_bighead.gif"
    if not a.record_only:
        train(a.steps)
    record()
