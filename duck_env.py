import numpy as np
import pymunk
import gymnasium as gym
from gymnasium import spaces
import pygame

class SimpleDuckEnv(gym.Env):
    def __init__(self, render=False):
        super().__init__()
        self.render_mode = "human" if render else None
        self.screen = None
        self.space = None

        self.action_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(10,), dtype=np.float32)

        self.max_steps = 500
        self.step_count = 0

    def _lowest(self, body):
        shape = list(body.shapes)[0]
        lowest = float("inf")
        for v in shape.get_vertices():
            world = body.local_to_world(v)
            lowest = min(lowest, world.y)
        return lowest

    def _create(self):
        self.space = pymunk.Space()
        self.space.gravity = (0, -800)

        # Ground
        ground = pymunk.Segment(
            pymunk.Body(body_type=pymunk.Body.STATIC),
            (-1000, 0), (2000, 0), 5
        )
        ground.friction = 1.0
        self.space.add(ground.body, ground)

        # Body
        self.body = pymunk.Body(5, pymunk.moment_for_box(5, (50, 30)))
        self.body.position = (100, 90)
        self.space.add(self.body, pymunk.Poly.create_box(self.body, (50, 30)))

        # Head
        self.head = pymunk.Body(1, pymunk.moment_for_box(1, (20, 25)))
        self.head.position = (100, 120)
        self.space.add(self.head, pymunk.Poly.create_box(self.head, (20, 25)))
        self.space.add(pymunk.PinJoint(self.body, self.head, (0, 15), (0, -12)))

        # Legs + feet
        self.legs = []
        self.feet = []
        self.hip_motors = []
        self.ankle_motors = []

        for side in [-1, 1]:
            # Leg
            leg = pymunk.Body(0.8, pymunk.moment_for_box(0.8, (10, 25)))
            leg.position = (100 + side * 12, 60)
            self.space.add(leg, pymunk.Poly.create_box(leg, (10, 25)))
            self.legs.append(leg)

            # Foot
            foot = pymunk.Body(0.3, pymunk.moment_for_box(0.3, (22, 8)))
            foot.position = (100 + side * 12, 22)
            self.space.add(foot, pymunk.Poly.create_box(foot, (22, 8)))
            self.feet.append(foot)

            # Joints + motors
            hip = pymunk.PivotJoint(self.body, leg, (side * 12, -15), (0, 12))
            ankle = pymunk.PivotJoint(leg, foot, (0, -12), (-6, 4))

            hip_m = pymunk.SimpleMotor(self.body, leg, 0)
            ankle_m = pymunk.SimpleMotor(leg, foot, 0)
            hip_m.max_force = 6000
            ankle_m.max_force = 2000

            self.space.add(hip, ankle, hip_m, ankle_m)
            self.hip_motors.append(hip_m)
            self.ankle_motors.append(ankle_m)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._create()
        self.step_count = 0
        return self._obs(), {}

    def _obs(self):
        obs = [
            self.body.position.x / 100,
            self.body.position.y / 100,
            self._lowest(self.body) / 100,
            self.feet[0].position.x / 100,
            self.feet[0].position.y / 100,
            self._lowest(self.feet[0]) / 100,
            self.feet[1].position.x / 100,
            self.feet[1].position.y / 100,
            self._lowest(self.feet[1]) / 100,
            self.body.velocity.x / 50,
        ]
        return np.array(obs, dtype=np.float32)

    def step(self, action):
        self.step_count += 1
        action = np.clip(action, -1, 1)

        for i in range(2):
            self.hip_motors[i].rate = action[i] * 4
            self.ankle_motors[i].rate = action[i + 2] * 4

        self.space.step(1 / 50)

        reward = self.body.velocity.x * 0.05
        reward += 0.2

        if self._lowest(self.feet[0]) < 6:
            reward += 0.3
        if self._lowest(self.feet[1]) < 6:
            reward += 0.3

        done = self._lowest(self.body) < 15 or self.step_count >= self.max_steps
        if done and self._lowest(self.body) < 15:
            reward -= 5

        return self._obs(), float(reward), done, False, {}

    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((600, 400))
        self.screen.fill((180, 220, 255))
        cam = self.body.position.x - 300

        def to_screen(pos):
            return int(pos.x - cam), int(350 - pos.y)

        # Body and head
        pygame.draw.circle(self.screen, (255, 200, 0), to_screen(self.body.position), 20)
        pygame.draw.circle(self.screen, (255, 180, 50), to_screen(self.head.position), 12)

        # Legs as rectangles
        for leg in self.legs:
            x, y = to_screen(leg.position)
            # rectangle centered on the leg (width 10, height 40)
            rect = pygame.Rect(x - 5, y - 20, 10, 40)
            pygame.draw.rect(self.screen, (200, 160, 60), rect)

        # Feet as rectangles
        for foot in self.feet:
            x, y = to_screen(foot.position)
            rect = pygame.Rect(x - 11, y - 4, 22, 8)
            pygame.draw.rect(self.screen, (255, 140, 0), rect)

        pygame.display.flip()

    def close(self):
        if self.screen:
            pygame.quit()