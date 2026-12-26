import time
import matplotlib.pyplot as plt
import numpy as np
from env.humanoid_hardcore_lidar import HumanoidHardcore


def plot_sensor_rays(env: HumanoidHardcore, save_path: str = "sensor_rays_step1.png") -> None:
    """Строит 3D-сцену и 2D-проекцию (XZ) лучей сенсоров на текущем шаге."""
    data = env._data
    fig = plt.figure(figsize=(13, 5.5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)

    sensors = [
        {
            "label": "Pelvis LiDAR",
            "color": "tab:blue",
            "xpos": data.xpos[env.waist_id],
            "xmat": data.xmat[env.waist_id].reshape(3, 3),
            "offset": env.lidar_offset,
            "local_dirs": env.dirs,
            "max_range": env.max_range,
            "dists": env._lidar_out[: env._n_pelvis_rays] * env.max_range,
        }
    ]

    if getattr(env, "use_head_lidar", False):
        sensors.append(
            {
                "label": "Head LiDAR",
                "color": "tab:orange",
                "xpos": data.geom_xpos[env.head_geom_id],
                "xmat": data.geom_xmat[env.head_geom_id].reshape(3, 3),
                "offset": env.head_lidar_offset,
                "local_dirs": env.head_dirs,
                "max_range": env.head_max_range,
                "dists": env._lidar_out[env._n_pelvis_rays :] * env.head_max_range,
            }
        )

    for s in sensors:
        rot = s["xmat"]
        origin = s["xpos"] + rot @ s["offset"]
        world_dirs = s["local_dirs"] @ rot.T
        dists = s["dists"]

        ax3d.scatter(
            origin[0], origin[1], origin[2],
            color=s["color"], s=60, label=s["label"], zorder=5,
        )
        ax2d.scatter(
            origin[0], origin[2],
            color=s["color"], s=60, label=s["label"], zorder=5,
        )

        for i in range(len(world_dirs)):
            end = origin + world_dirs[i] * dists[i]
            hit = dists[i] < s["max_range"] - 1e-4

            # 3D
            ax3d.plot(
                [origin[0], end[0]],
                [origin[1], end[1]],
                [origin[2], end[2]],
                color=s["color"], alpha=0.55, linewidth=1.0,
            )
            if hit:
                ax3d.scatter(end[0], end[1], end[2], color=s["color"], s=14, alpha=0.9)

            # 2D вид сбоку (X-Z)
            ax2d.plot(
                [origin[0], end[0]],
                [origin[2], end[2]],
                color=s["color"], alpha=0.55, linewidth=1.0,
            )
            if hit:
                ax2d.scatter(end[0], end[2], color=s["color"], s=14, alpha=0.9)

    ax3d.set_title("3D view of sensor's rays")
    ax3d.set_xlabel("X (м)")
    ax3d.set_ylabel("Y (м)")
    ax3d.set_zlabel("Z (м)")
    ax3d.legend(loc="upper right")

    ax2d.set_title("Side Projection X–Z")
    ax2d.set_xlabel("X (м)")
    ax2d.set_ylabel("Z (м)")
    ax2d.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, label="Уровень пола Z=0")
    ax2d.grid(True, alpha=0.3)
    ax2d.axis("equal")
    ax2d.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved sensor rays plot to {save_path}")


def benchmark_step(n_warmup: int = 200, n_steps: int = 2000) -> None:
    env = HumanoidHardcore(render_mode=None)
    env.reset(seed=0)

    # Шаг 1: делаем один шаг и сохраняем график лучей сенсоров
    _, _, term, trunc, _ = env.step(env.action_space.sample())
    plot_sensor_rays(env, save_path="sensor_rays_step1.png")
    if term or trunc:
        env.reset()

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
