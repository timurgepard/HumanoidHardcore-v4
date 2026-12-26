from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import gymnasium as gym
import gymnasium.envs.mujoco.humanoid_v4 as humanoid_v4
import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
BASE_XML = PROJECT_ROOT / "assets" / "humanoid_base.xml"
OUT_XML = PROJECT_ROOT / "_terrain_cache" / "humanoid_slabs.xml"


def _make_humanoid_xml(xml_path: str, render_mode: str | None = None):
    kwargs = {"render_mode": render_mode} if render_mode is not None else {}
    try:
        return gym.make("Humanoid-v4", xml_file=xml_path, frame_skip=5, **kwargs)
    except TypeError:
        orig_init = humanoid_v4.MujocoEnv.__init__

        def _patched_init(self, model_path, *args, **init_kwargs):
            self.metadata["render_fps"] = 60
            return orig_init(self, xml_path, *args, **init_kwargs)

        with patch.object(humanoid_v4.MujocoEnv, "__init__", _patched_init):
            return gym.make("Humanoid-v4", **kwargs)


def make_xml(
    n_slabs: int = 240,
    slab_x: float = 1.0,
    width_y: float = 40.0,
    thick: float = 0.6,
    floor_z: float = -0.618,
) -> Path:
    root = ET.parse(BASE_XML).getroot()
    world = root.find("worldbody")

    for g in world.findall("geom"):
        if g.get("name") == "floor":
            g.attrib.pop("material", None)
            g.set("rgba", "0 0 0 0")
            g.set("pos", f"0 0 {floor_z}")
            g.set("group", "1")

    hx, hy, hz = slab_x / 2, width_y / 2, thick / 2
    for i in range(n_slabs):
        cx = -12.0 + (i + 0.5) * slab_x
        ET.SubElement(
            world,
            "geom",
            name=f"slab_{i}",
            type="box",
            group="1",
            pos=f"{cx:.3f} 0 {-hz:.3f}",
            size=f"{hx:.3f} {hy:.3f} {hz:.3f}",
            condim="3",
            friction="1 .1 .1",
            material="",          # отключает дефолтный material="geom" из <default>
            rgba="0.55 0.55 0.58 1"
        )

    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(OUT_XML, encoding="utf-8", xml_declaration=True)
    return OUT_XML


def _pitch_matrix_y(pitch_rad: float) -> np.ndarray:
    """Поворот вокруг Y: pitch < 0 -> наклон вниз к -Z, pitch > 0 -> вверх к +Z."""
    c = math.cos(pitch_rad)
    s = math.sin(pitch_rad)
    return np.array(
        [
            [c, 0.0, -s],
            [0.0, 1.0, 0.0],
            [s, 0.0, c],
        ],
        dtype=np.float64,
    )


def _build_lidar_dirs(
    n_horiz_rays: int = 4,
    n_vert_rays: int = 4,
    horiz_fov_deg: float = 45.0,
    vert_fov_deg: float = 45.0,
    vert_center_deg: float = -45.0,
    mode: str = "grid",
    projection: str = "pinhole",
) -> np.ndarray:
    if mode == "grid":
        if projection == "pinhole":
            tan_h = math.tan(math.radians(horiz_fov_deg / 2.0))
            tan_v = math.tan(math.radians(vert_fov_deg / 2.0))
            ty = np.linspace(-tan_h, tan_h, n_horiz_rays)
            tz = np.linspace(-tan_v, tan_v, n_vert_rays)
            ty_grid, tz_grid = np.meshgrid(ty, tz, indexing="ij")
            local_dirs = np.stack(
                [
                    np.ones_like(ty_grid.ravel()),
                    ty_grid.ravel(),
                    tz_grid.ravel(),
                ],
                axis=1,
            )
            local_dirs /= np.maximum(
                np.linalg.norm(local_dirs, axis=1, keepdims=True), 1e-12
            )
            rot_pitch = _pitch_matrix_y(math.radians(vert_center_deg))
            dirs = local_dirs @ rot_pitch.T
        elif projection == "angular":
            yaw = np.linspace(
                -math.radians(horiz_fov_deg / 2.0),
                math.radians(horiz_fov_deg / 2.0),
                n_horiz_rays,
            )
            pitch = np.linspace(
                math.radians(vert_center_deg - vert_fov_deg / 2.0),
                math.radians(vert_center_deg + vert_fov_deg / 2.0),
                n_vert_rays,
            )
            yaw_grid, pitch_grid = np.meshgrid(yaw, pitch, indexing="ij")
            yaw_flat = yaw_grid.ravel()
            pitch_flat = pitch_grid.ravel()
            dirs = np.stack(
                [
                    np.cos(pitch_flat) * np.cos(yaw_flat),
                    np.cos(pitch_flat) * np.sin(yaw_flat),
                    np.sin(pitch_flat),
                ],
                axis=1,
            )
        else:
            raise ValueError(
                f"Unknown lidar projection: {projection!r}. Expected 'pinhole' or 'angular'."
            )
    elif mode == "cross":
        yaw = np.linspace(
            -math.radians(horiz_fov_deg / 2.0),
            math.radians(horiz_fov_deg / 2.0),
            n_horiz_rays,
        )
        pitch = np.linspace(
            math.radians(vert_center_deg - vert_fov_deg / 2.0),
            math.radians(vert_center_deg + vert_fov_deg / 2.0),
            n_vert_rays,
        )
        horiz_dirs = np.stack(
            [np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)],
            axis=1,
        )
        vert_dirs = np.stack(
            [np.cos(pitch), np.zeros_like(pitch), np.sin(pitch)],
            axis=1,
        )
        dirs = np.concatenate([horiz_dirs, vert_dirs], axis=0)
    else:
        raise ValueError(f"Unknown lidar mode: {mode!r}. Expected 'grid' or 'cross'.")

    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    return (dirs / np.maximum(norms, 1e-12)).astype(np.float64)


class HumanoidHardcore(gym.Wrapper):
    def __init__(
        self,
        # Основной (нижний) сенсор на pelvis
        n_horiz_rays: int = 4,
        n_vert_rays: int = 4,
        lidar_mode: str = "grid",
        lidar_projection: str = "pinhole",
        horiz_fov_deg: float = 45.0,
        vert_fov_deg: float = 45.0,
        vert_center_deg: float = -45.0,
        max_range: float = 4.0,
        render_mode: str | None = None,
        floor_z: float = -0.618,
        width_y: float = 40.0,
        lidar_offset: tuple[float, float, float] = (0.12, 0.0, 0.05),
        filter_slabs_only: bool = False,
        # Второй сенсор на голове (в humanoid_base.xml 'head' — это geom внутри body 'torso')
        use_head_lidar: bool = True,
        head_geom_name: str = "head",
        head_n_horiz_rays: int = 4,
        head_n_vert_rays: int = 4,
        head_lidar_mode: str = "grid",
        head_lidar_projection: str = "pinhole",
        head_horiz_fov_deg: float = 45.0,
        head_vert_fov_deg: float = 45.0,
        head_vert_center_deg: float = -45.0,
        head_max_range: float = 4.0,
        head_lidar_offset: tuple[float, float, float] = (0.09, 0.0, 0.),
    ):
        xml_path = make_xml(width_y=width_y, floor_z=floor_z)
        env = _make_humanoid_xml(str(xml_path), render_mode=render_mode)
        super().__init__(env)

        model = env.unwrapped.model
        self._model = model
        self._data = env.unwrapped.data

        self.slab_ids = [
            i
            for i in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("slab_")
        ]
        self._slab_id_set = frozenset(self.slab_ids)
        self.filter_slabs_only = bool(filter_slabs_only)
        self.slab_x = model.geom_pos[self.slab_ids, 0].copy()
        self.slab_hz = model.geom_size[self.slab_ids, 2].copy()

        # 1) Сенсор на тазу (pelvis)
        self.waist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        if self.waist_id < 0:
            raise ValueError("Body 'pelvis' not found in MuJoCo model.")

        self.dirs = _build_lidar_dirs(
            n_horiz_rays=n_horiz_rays,
            n_vert_rays=n_vert_rays,
            horiz_fov_deg=horiz_fov_deg,
            vert_fov_deg=vert_fov_deg,
            vert_center_deg=vert_center_deg,
            mode=lidar_mode,
            projection=lidar_projection,
        )
        self.max_range = float(max_range)
        self._inv_max_range = np.float32(1.0 / self.max_range)
        self.lidar_offset = np.asarray(lidar_offset, dtype=np.float64)
        self._n_pelvis_rays = len(self.dirs)

        # 2) Сенсор на голове (привязка к geom 'head', bodyexclude = его родительский body 'torso')
        self.use_head_lidar = bool(use_head_lidar)
        if self.use_head_lidar:
            self.head_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, head_geom_name)
            if self.head_geom_id < 0:
                raise ValueError(
                    f"Geom {head_geom_name!r} not found in MuJoCo model. "
                    "Check geom names in humanoid_base.xml."
                )
            self.head_body_id = int(model.geom_bodyid[self.head_geom_id])
            self.head_dirs = _build_lidar_dirs(
                n_horiz_rays=head_n_horiz_rays,
                n_vert_rays=head_n_vert_rays,
                horiz_fov_deg=head_horiz_fov_deg,
                vert_fov_deg=head_vert_fov_deg,
                vert_center_deg=head_vert_center_deg,
                mode=head_lidar_mode,
                projection=head_lidar_projection,
            )
            self.head_max_range = float(head_max_range)
            self._inv_head_max_range = np.float32(1.0 / self.head_max_range)
            self.head_lidar_offset = np.asarray(head_lidar_offset, dtype=np.float64)
            self._n_head_rays = len(self.head_dirs)
        else:
            self.head_geom_id = -1
            self.head_body_id = -1
            self.head_dirs = np.empty((0, 3), dtype=np.float64)
            self.head_max_range = float(head_max_range)
            self._inv_head_max_range = np.float32(1.0 / self.head_max_range)
            self.head_lidar_offset = np.zeros(3, dtype=np.float64)
            self._n_head_rays = 0

        self.mask = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
        self.rng = np.random.default_rng(0)

        self._obs_dim = int(env.observation_space.shape[0])
        self._n_rays = self._n_pelvis_rays + self._n_head_rays
        self.observation_space = gym.spaces.Box(
            -np.inf,
            np.inf,
            shape=(self._obs_dim + self._n_rays,),
            dtype=np.float32,
        )

        # Буферы для ускорения step()/reset() без лишних аллокаций
        self._obs_buf = np.empty(self._obs_dim + self._n_rays, dtype=np.float32)
        self._lidar_out = np.empty(self._n_rays, dtype=np.float32)
        self._world_dirs = np.empty((self._n_pelvis_rays, 3), dtype=np.float64)
        self._head_world_dirs = np.empty((self._n_head_rays, 3), dtype=np.float64)
        self._origin_buf = np.empty(3, dtype=np.float64)
        self._vec_buf = np.empty(3, dtype=np.float64)
        self._gid = np.zeros(1, dtype=np.int32)

        self._slab_ids_arr = np.asarray(self.slab_ids, dtype=np.int32)
        t = np.clip((self.slab_x - 2.0) / 120.0, 0.0, 1.0)
        caps = 0.01 + 0.34 * (t * t * (3.0 - 2.0 * t))
        caps[np.abs(self.slab_x) <= 2.0] = 0.0
        self._slab_caps = caps
        self._slab_zero_prob = 0.25
        self._slab_base_z = -self.slab_hz

    def _cast_sensor(
        self,
        body_exclude: int,
        xpos: np.ndarray,
        xmat_flat: np.ndarray,
        offset: np.ndarray,
        local_dirs: np.ndarray,
        world_dirs_buf: np.ndarray,
        max_range: float,
        inv_max_range: np.float32,
        out_slice: np.ndarray,
    ) -> None:
        model, data = self._model, self._data
        rot = xmat_flat.reshape(3, 3)
        np.copyto(self._origin_buf, xpos)
        if np.any(offset):
            self._origin_buf += rot @ offset
        np.matmul(local_dirs, rot.T, out=world_dirs_buf)

        out_slice.fill(1.0)
        gid = self._gid
        mask = self.mask
        vec_buf = self._vec_buf
        slab_set = self._slab_id_set
        filter_slabs = self.filter_slabs_only

        for i in range(len(local_dirs)):
            np.copyto(vec_buf, world_dirs_buf[i])
            dist = mujoco.mj_ray(model, data, self._origin_buf, vec_buf, mask, 1, body_exclude, gid)
            if 0.0 <= dist <= max_range:
                if not filter_slabs or int(gid[0]) in slab_set:
                    out_slice[i] = np.float32(dist) * inv_max_range

    def _lidar(self) -> np.ndarray:
        data = self._data
        out = self._lidar_out
        self._cast_sensor(
            body_exclude=self.waist_id,
            xpos=data.xpos[self.waist_id],
            xmat_flat=data.xmat[self.waist_id],
            offset=self.lidar_offset,
            local_dirs=self.dirs,
            world_dirs_buf=self._world_dirs,
            max_range=self.max_range,
            inv_max_range=self._inv_max_range,
            out_slice=out[: self._n_pelvis_rays],
        )
        if self.use_head_lidar:
            self._cast_sensor(
                body_exclude=self.head_body_id,
                xpos=data.geom_xpos[self.head_geom_id],
                xmat_flat=data.geom_xmat[self.head_geom_id],
                offset=self.head_lidar_offset,
                local_dirs=self.head_dirs,
                world_dirs_buf=self._head_world_dirs,
                max_range=self.head_max_range,
                inv_max_range=self._inv_head_max_range,
                out_slice=out[self._n_pelvis_rays :],
            )
        return out

    def reset(self, **kwargs):
        if "seed" in kwargs and kwargs["seed"] is not None:
            self.rng = np.random.default_rng(kwargs["seed"])

        n_slabs = len(self._slab_ids_arr)
        bumps = self.rng.uniform(0.0, self._slab_caps)
        zero_mask = self.rng.random(n_slabs) < self._slab_zero_prob
        bumps[zero_mask] = 0.0
        self._model.geom_pos[self._slab_ids_arr, 2] = bumps + self._slab_base_z

        obs, info = self.env.reset(**kwargs)
        self._obs_buf[: self._obs_dim] = obs
        self._obs_buf[self._obs_dim :] = self._lidar()
        return self._obs_buf.copy(), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self._obs_buf[: self._obs_dim] = obs
        self._obs_buf[self._obs_dim :] = self._lidar()
        return self._obs_buf.copy(), r, term, trunc, info
