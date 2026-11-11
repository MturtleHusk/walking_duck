import pygame
import imageio
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from duck_env import SimpleDuckEnv

# Train
env = DummyVecEnv([lambda: SimpleDuckEnv()])
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100_000)   # much more training
model.save("simple_duck")

# Record GIF
model = PPO.load("simple_duck")
env = SimpleDuckEnv(render=True)
obs, _ = env.reset()
frames = []

for _ in range(300):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _, _ = env.step(action)
    env.render()

    frame = pygame.surfarray.array3d(env.screen)
    frame = frame.transpose(1, 0, 2)
    frames.append(frame)

    if done:
        break

env.close()
imageio.mimsave("duck.gif", frames, fps=20)
print("Saved duck.gif")