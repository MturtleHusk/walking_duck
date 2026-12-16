"""A simple 2D duck that learns to walk gently.

Physics: pymunk.  RL interface: gymnasium.

What changed from the first version (and why it matters for learning):
  * The duck can now "feel" its balance: observations include body tilt,
    spin, joint angles and whether each foot is touching the ground.
  * Joints have limits, and actions are target joint angles (a gentle,
    springy "PD" controller) instead of raw spin speeds.  That makes
    smooth movements much easier to learn.
  * The reward pays for walking forward at a calm target speed, staying
    upright, and using little effort - not for just standing still.
  * The head is rigidly attached (no more floppy head), and drawing uses
    the real rotated shapes, so the GIF shows what the physics is doing.
"""
import os

import gymnasium as gym
import numpy as np
import pymunk
from gymnasium import spaces

GROUND_Y = 5.0          # top surface of the ground segment
BODY_W, BODY_H = 50, 30
LEG_W, LEG_L = 8, 28
FOOT_W, FOOT_H = 22, 6
HIP_LIMIT = 0.9         # radians the leg can swing either way
ANKLE_LIMIT = 0.6
NO_SELF_COLLIDE = pymunk.ShapeFilter(group=1)


class SimpleDuckEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 30}

    def __init__(self, render=False, render_mode=None, target_speed=40.0, big_head=False):
        super().__init__()
        self.render_mode = render_mode or ("rgb_array" if render else None)
        self.screen = None
        self.target_speed = target_speed      # pixels / second: a gentle stroll
        self.big_head = big_head              # silly mode: head twice the size of the body

        # Actions: target angle for left hip, right hip, left ankle, right ankle
        self.action_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(17,), dtype=np.float32)

        self.dt = 1 / 60
        self.substeps = 2                    # physics steps per action (30 actions/s)
        self.max_steps = 600                 # 20 seconds
        self.step_count = 0
        self.prev_action = np.zeros(4, dtype=np.float32)

    # ------------------------------------------------------------------ setup
    def _box(self, mass, size, pos, friction=0.8):
        body = pymunk.Body(mass, pymunk.moment_for_box(mass, size))
        body.position = pos
        shape = pymunk.Poly.create_box(body, size)
        shape.friction = friction
        shape.filter = NO_SELF_COLLIDE
        self.space.add(body, shape)
        return body, shape

    def _create(self):
        self.space = pymunk.Space()
        self.space.gravity = (0, -800)

        ground = pymunk.Segment(self.space.static_body, (-1000, 0), (100000, 0), GROUND_Y)
        ground.friction = 1.0
        self.space.add(ground)

        # Stack the duck so its feet start exactly on the ground (no drop).
        foot_y = GROUND_Y + FOOT_H / 2
        ankle_y = foot_y + FOOT_H / 2
        leg_y = ankle_y + LEG_L / 2
        hip_y = ankle_y + LEG_L
        body_y = hip_y + BODY_H / 2
        x0 = 100

        # Body with the head + beak built in as extra shapes (rigid, not floppy)
        self.body, body_shape = self._box(5, (BODY_W, BODY_H), (x0, body_y))
        body_shape.mass = 4.0   # with several shapes, pymunk sums shape masses
        self.body_shapes = [body_shape]
        if self.big_head:
            # Silly mode: a 55x55 head has about twice the area of the 50x30 body,
            # and twice its mass, perched on the front of the body.
            head = pymunk.Poly(self.body, [(-5, 12), (50, 12), (50, 67), (-5, 67)])
            beak = pymunk.Poly(self.body, [(50, 32), (72, 38), (50, 44)])
            head_mass, beak_mass = 8.0, 0.5
            self.eye_pos = (36, 52)
            self.eye_r = 4
        else:
            head = pymunk.Poly(self.body, [(14, 10), (30, 10), (30, 30), (14, 30)])
            beak = pymunk.Poly(self.body, [(30, 18), (42, 21), (30, 24)])
            head_mass, beak_mass = 0.3, 0.3
            self.eye_pos = (24, 23)
            self.eye_r = 2
        for s, m in ((head, head_mass), (beak, beak_mass)):
            s.mass = m
            s.filter = NO_SELF_COLLIDE
            self.space.add(s)
        self.body_shapes += [head, beak]

        self.legs, self.feet, self.joints = [], [], []
        for side in (-1, 1):
            hx = side * 10
            leg, _ = self._box(0.6, (LEG_W, LEG_L), (x0 + hx, leg_y))
            foot, _ = self._box(0.3, (FOOT_W, FOOT_H), (x0 + hx + 5, foot_y), friction=1.5)

            self.space.add(pymunk.PivotJoint(self.body, leg, (x0 + hx, hip_y)))
            self.space.add(pymunk.PivotJoint(leg, foot, (x0 + hx, ankle_y)))
            self.space.add(pymunk.RotaryLimitJoint(self.body, leg, -HIP_LIMIT, HIP_LIMIT))
            self.space.add(pymunk.RotaryLimitJoint(leg, foot, -ANKLE_LIMIT, ANKLE_LIMIT))

            hip_m = pymunk.SimpleMotor(self.body, leg, 0)
            ankle_m = pymunk.SimpleMotor(leg, foot, 0)
            hip_m.max_force = 60000
            ankle_m.max_force = 20000
            self.space.add(hip_m, ankle_m)

            self.legs.append(leg)
            self.feet.append(foot)
            self.joints.append((self.body, leg, hip_m, HIP_LIMIT))
            self.joints.append((leg, foot, ankle_m, ANKLE_LIMIT))
        # order joints: L hip, R hip, L ankle, R ankle (matches the action)
        self.joints = [self.joints[0], self.joints[2], self.joints[1], self.joints[3]]

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _rel_angle(a, b):
        return b.angle - a.angle

    def _foot_contact(self, foot):
        lowest = min(foot.local_to_world(v).y for v in list(foot.shapes)[0].get_vertices())
        return 1.0 if lowest < GROUND_Y + 1.5 else 0.0

    def _height(self):
        return self.body.position.y

    def _obs(self):
        b = self.body
        obs = [
            np.sin(b.angle), np.cos(b.angle), b.angular_velocity / 5,
            b.velocity.x / 50, b.velocity.y / 50, (self._height() - 55) / 20,
        ]
        for a, c, _, lim in self.joints:
            obs.append(self._rel_angle(a, c) / lim)
        for a, c, _, _ in self.joints:
            obs.append((c.angular_velocity - a.angular_velocity) / 10)
        obs += [self._foot_contact(f) for f in self.feet]
        obs.append(np.sin(self.step_count * self.dt * self.substeps * 2 * np.pi))  # gait clock hint
        return np.array(obs, dtype=np.float32)

    # ----------------------------------------------------------------- API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._create()
        self.step_count = 0
        self.prev_action = np.zeros(4, dtype=np.float32)
        # small random nudge so the policy learns to be robust
        for _, c, _, _ in self.joints:
            c.angular_velocity = self.np_random.uniform(-0.3, 0.3)
        return self._obs(), {}

    def step(self, action):
        self.step_count += 1
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        x_before = self.body.position.x

        for _ in range(self.substeps):
            # PD-style servo: spin each joint toward its target angle
            for (a, c, motor, lim), act in zip(self.joints, action):
                target = act * lim
                err = target - self._rel_angle(a, c)
                rel_vel = c.angular_velocity - a.angular_velocity
                # (pymunk's SimpleMotor spins body a relative to b, hence the minus)
                motor.rate = -float(np.clip(12 * err - 0.5 * rel_vel, -8, 8))
            self.space.step(self.dt)

        vx = (self.body.position.x - x_before) / (self.dt * self.substeps)
        tilt = self.body.angle

        # Reward: walk forward at a calm speed, stay level, move smoothly.
        speed_reward = 1.0 - min(abs(vx - self.target_speed) / self.target_speed, 1.5)
        upright = -1.5 * tilt ** 2 - 0.05 * self.body.angular_velocity ** 2
        effort = -0.05 * float(np.sum(action ** 2))
        jerk = -0.1 * float(np.sum((action - self.prev_action) ** 2))
        bounce = -0.002 * self.body.velocity.y ** 2
        reward = speed_reward + 0.5 + upright + effort + jerk + bounce
        self.prev_action = action

        fell = abs(tilt) > 0.8 or self._height() < 40
        if fell:
            reward -= 20
        truncated = self.step_count >= self.max_steps

        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), fell, truncated, {"vx": vx}

    # -------------------------------------------------------------- render
    def render(self):
        import pygame
        if self.screen is None:
            if self.render_mode != "human":
                os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            pygame.init()
            size = (600, 300)
            self.screen = (pygame.display.set_mode(size) if self.render_mode == "human"
                           else pygame.Surface(size))
        self.screen.fill((180, 220, 255))
        cam = self.body.position.x - 250

        def S(p):
            return int(p.x - cam), int(260 - p.y)

        # ground with tick marks so you can see the duck moving
        pygame.draw.rect(self.screen, (110, 180, 90), (0, 260 - GROUND_Y, 600, 60))
        start = int(cam // 50) * 50
        for gx in range(start, start + 700, 50):
            pygame.draw.line(self.screen, (80, 140, 70), (gx - cam, 255), (gx - cam, 265), 2)

        def poly(body, shape, color):
            pts = [S(body.local_to_world(v)) for v in shape.get_vertices()]
            pygame.draw.polygon(self.screen, color, pts)

        for leg, foot in zip(self.legs, self.feet):
            poly(leg, list(leg.shapes)[0], (230, 140, 30))
            poly(foot, list(foot.shapes)[0], (255, 120, 0))
        body, head, beak = self.body_shapes
        poly(self.body, body, (255, 210, 40))
        poly(self.body, head, (255, 220, 60))
        poly(self.body, beak, (255, 120, 0))
        eye = self.body.local_to_world(self.eye_pos)
        pygame.draw.circle(self.screen, (0, 0, 0), S(eye), self.eye_r)

        if self.render_mode == "human":
            pygame.display.flip()
        return np.transpose(pygame.surfarray.array3d(self.screen), (1, 0, 2))

    def close(self):
        if self.screen is not None:
            import pygame
            pygame.quit()
            self.screen = None
