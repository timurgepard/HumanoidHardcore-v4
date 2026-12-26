import time
import numpy as np
from env.humanoid_hardcore_lidar import HumanoidHardcore


def benchmark_step(n_warmup: int = 200, n_steps: int = 2000) -> None:
    env = HumanoidHardcore(render_mode="Human")
    env.reset(seed=0)

    for _ in range(n_warmup):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()

    t0 = time.perf_counter()
    done_episodes = 0
    for _ in range(n_steps):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            done_episodes += 1
            env.reset()
    dt = time.perf_counter() - t0

    print(f"steps={n_steps}, elapsed={dt:.3f}s, fps={n_steps / dt:.1f}, resets={done_episodes}")
    env.close()


if __name__ == "__main__":
    benchmark_step()