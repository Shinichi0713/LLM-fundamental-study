# coop_transport/config.py
"""設定管理モジュール"""

import os
from dataclasses import dataclass, field
from typing import List, Optional

import yaml


@dataclass
class RobotConfig:
    radius: float = 0.3
    height: float = 0.8
    mass: float = 5.0
    max_linear_speed: float = 1.0
    max_angular_speed: float = 1.0
    grip_range: float = 0.35
    camera_width: int = 64
    camera_height: int = 64
    camera_fov: float = 60.0
    camera_near: float = 0.1
    camera_far: float = 15.0
    camera_offset: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.5])


@dataclass
class CargoConfig:
    size: List[float] = field(default_factory=lambda: [0.8, 0.4, 0.3])
    mass: float = 20.0
    grip_tolerance: float = 0.08
    drop_distance_threshold: float = 1.0
    grip_point_offset: List[float] = field(default_factory=lambda: [0.4, 0.0, 0.0])


@dataclass
class MapConfig:
    path_width: float = 2.5
    num_obstacles: int = 5
    corridor_length: float = 10.0
    wall_height: float = 1.0
    curriculum: bool = True
    difficulty: float = 0.0


@dataclass
class RewardConfig:
    time_penalty: float = -0.01
    goal_reward: float = 100.0
    distance_reward_scale: float = 1.0
    grip_success_reward: float = 5.0
    drop_penalty: float = -10.0
    collision_penalty: float = -5.0
    formation_reward_enabled: bool = True
    corner_formation_bonus: float = 2.0
    partner_collision_penalty: float = -2.0


@dataclass
class PhysicsConfig:
    engine: str = "pybullet"
    timestep: float = 0.02
    gravity: List[float] = field(default_factory=lambda: [0.0, 0.0, -9.81])
    num_solver_iterations: int = 10


@dataclass
class EnvConfig:
    max_steps: int = 1000
    render_mode: Optional[str] = None
    seed: Optional[int] = None
    robot: RobotConfig = field(default_factory=RobotConfig)
    cargo: CargoConfig = field(default_factory=CargoConfig)
    map: MapConfig = field(default_factory=MapConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)


def load_config(path: Optional[str] = None) -> EnvConfig:
    """YAML設定ファイルを読み込む"""
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    
    if not os.path.exists(path):
        return EnvConfig()
    
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    
    return _dict_to_config(data)


def _dict_to_config(data: dict) -> EnvConfig:
    return EnvConfig(
        max_steps=data.get("max_steps", 1000),
        render_mode=data.get("render_mode"),
        seed=data.get("seed"),
        robot=RobotConfig(**data.get("robot", {})),
        cargo=CargoConfig(**data.get("cargo", {})),
        map=MapConfig(**data.get("map", {})),
        rewards=RewardConfig(**data.get("rewards", {})),
        physics=PhysicsConfig(**data.get("physics", {})),
    )


# coop_transport/physics.py
"""PyBullet物理エンジンラッパー"""

from typing import Dict, Optional, Tuple

import numpy as np

try:
    import pybullet as p
    import pybullet_data
except ImportError:
    p = None
    pybullet_data = None


class PhysicsEngine:
    """PyBullet物理シミュレーションの管理クラス"""
    
    def __init__(self, config):
        self.config = config
        self.client_id: Optional[int] = None
        self.plane_id: Optional[int] = None
        
    def connect(self, render_mode: Optional[str] = None):
        """物理エンジンに接続"""
        if p is None:
            raise ImportError("PyBulletがインストールされていません。pip install pybullet を実行してください。")
        
        if render_mode == "human":
            self.client_id = p.connect(p.GUI)
        else:
            self.client_id = p.connect(p.DIRECT)
        
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(*self.config.gravity, physicsClientId=self.client_id)
        p.setPhysicsEngineParameter(
            fixedTimeStep=self.config.timestep,
            numSolverIterations=self.config.num_solver_iterations,
            physicsClientId=self.client_id,
        )
        
        # 地面を生成
        self.plane_id = p.loadURDF("plane.urdf", physicsClientId=self.client_id)
        
    def disconnect(self):
        """物理エンジンから切断"""
        if self.client_id is not None:
            p.disconnect(physicsClientId=self.client_id)
            self.client_id = None
            
    def step_simulation(self):
        """1ステップ物理シミュレーションを進める"""
        p.stepSimulation(physicsClientId=self.client_id)
        
    def reset(self):
        """物理世界をリセット"""
        if self.client_id is not None:
            p.resetSimulation(physicsClientId=self.client_id)
            
    def create_box(
        self,
        position: np.ndarray,
        size: np.ndarray,
        mass: float,
        color: Optional[np.ndarray] = None,
        static: bool = False,
        collision_frame: Optional[np.ndarray] = None,
    ) -> int:
        """箱型の剛体を生成"""
        if static:
            mass = 0.0
            
        half_extents = np.array(size) / 2.0
        
        shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            collisionFramePosition=collision_frame if collision_frame is not None else [0, 0, 0],
            physicsClientId=self.client_id,
        )
        
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=color if color is not None else [0.5, 0.5, 0.5, 1.0],
            physicsClientId=self.client_id,
        )
        
        body_id = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=shape,
            baseVisualShapeIndex=visual,
            basePosition=position,
            physicsClientId=self.client_id,
        )
        return body_id
    
    def create_cylinder(
        self,
        position: np.ndarray,
        radius: float,
        height: float,
        mass: float,
        color: Optional[np.ndarray] = None,
    ) -> int:
        """円柱の剛体を生成（ロボット本体用）"""
        shape = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=radius,
            height=height,
            physicsClientId=self.client_id,
        )
        visual = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=radius,
            length=height,
            rgbaColor=color if color is not None else [0.2, 0.4, 0.8, 1.0],
            physicsClientId=self.client_id,
        )
        body_id = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=shape,
            baseVisualShapeIndex=visual,
            basePosition=position,
            physicsClientId=self.client_id,
        )
        # 摩擦を設定
        p.changeDynamics(
            body_id, -1,
            lateralFriction=1.0,
            spinningFriction=0.1,
            rollingFriction=0.1,
            physicsClientId=self.client_id,
        )
        return body_id
    
    def create_constraint(
        self,
        parent_id: int,
        parent_link: int,
        child_id: int,
        child_link: int,
        joint_type: int,
        joint_axis: np.ndarray,
        parent_frame: np.ndarray,
        child_frame: np.ndarray,
    ) -> int:
        """拘束（constraint）を生成"""
        return p.createConstraint(
            parentBodyUniqueId=parent_id,
            parentLinkIndex=parent_link,
            childBodyUniqueId=child_id,
            childLinkIndex=child_link,
            jointType=joint_type,
            jointAxis=joint_axis,
            parentFramePosition=parent_frame,
            childFramePosition=child_frame,
            physicsClientId=self.client_id,
        )
    
    def remove_constraint(self, constraint_id: int):
        """拘束を削除"""
        p.removeConstraint(constraint_id, physicsClientId=self.client_id)
        
    def get_body_pose(self, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """剛体の位置・姿勢を取得"""
        pos, orn = p.getBasePositionAndOrientation(body_id, physicsClientId=self.client_id)
        return np.array(pos), np.array(orn)
    
    def get_body_velocity(self, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """剛体の速度・角速度を取得"""
        vel, ang = p.getBaseVelocity(body_id, physicsClientId=self.client_id)
        return np.array(vel), np.array(ang)
    
    def apply_velocity_control(
        self,
        body_id: int,
        linear_velocity: np.ndarray,
        angular_velocity: np.ndarray,
    ):
        """速度制御を適用（2D移動: z方向とx/y回転は制限）"""
        p.resetBaseVelocity(
            body_id,
            linearVelocity=[linear_velocity[0], linear_velocity[1], 0],
            angularVelocity=[0, 0, angular_velocity[2] if len(angular_velocity) > 2 else angular_velocity],
            physicsClientId=self.client_id,
        )
        
    def apply_force_torque(
        self,
        body_id: int,
        force: np.ndarray,
        torque: np.ndarray,
        position: Optional[np.ndarray] = None,
    ):
        """力・トルクを適用"""
        if position is None:
            p.applyExternalForce(
                body_id, -1, force, [0, 0, 0],
                p.LINK_FRAME,
                physicsClientId=self.client_id,
            )
        else:
            p.applyExternalForce(
                body_id, -1, force, position,
                p.WORLD_FRAME,
                physicsClientId=self.client_id,
            )
        p.applyExternalTorque(
            body_id, -1, torque,
            p.LINK_FRAME,
            physicsClientId=self.client_id,
        )
    
    def get_camera_image(
        self,
        camera_pos: np.ndarray,
        target_pos: np.ndarray,
        up_vector: np.ndarray,
        width: int,
        height: int,
        fov: float,
        near: float,
        far: float,
    ) -> np.ndarray:
        """カメラ画像を取得"""
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=camera_pos,
            cameraTargetPosition=target_pos,
            cameraUpVector=up_vector,
            physicsClientId=self.client_id,
        )
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=fov,
            aspect=width / height,
            nearVal=near,
            farVal=far,
            physicsClientId=self.client_id,
        )
        
        img = p.getCameraImage(
            width, height,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
            if self.config.engine == "pybullet" else p.ER_TINY_RENDERER,
            physicsClientId=self.client_id,
        )
        
        rgb = np.array(img[2], dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
        return rgb
    
    def get_contact_points(self, body_a: int, body_b: int) -> list:
        """2つの剛体間の接触点を取得"""
        return p.getContactPoints(body_a, body_b, physicsClientId=self.client_id)
    
    def is_body_below_height(self, body_id: int, threshold: float = 0.1) -> bool:
        """剛体が地面近く（落下）かどうか"""
        pos, _ = self.get_body_pose(body_id)
        return pos[2] < threshold
    
    def ray_test(self, from_pos: np.ndarray, to_pos: np.ndarray) -> list:
        """レイキャスト"""
        return p.rayTest(from_pos, to_pos, physicsClientId=self.client_id)


# coop_transport/robot.py
"""歩行ロボットクラス"""

import numpy as np

from .physics import PhysicsEngine


class Robot:
    """歩行ロボットエージェント"""
    
    def __init__(
        self,
        robot_id: str,
        start_pos: np.ndarray,
        start_yaw: float,
        config,
        physics: PhysicsEngine,
    ):
        self.robot_id = robot_id
        self.config = config
        self.physics = physics
        self.grip_state = False
        self.grip_constraint_id: int = -1
        
        # 初期姿勢（クォータニオン）
        self.start_pos = np.array(start_pos)
        self.start_yaw = start_yaw
        orn = p.getQuaternionFromEuler([0, 0, start_yaw])
        
        # ロボット本体を生成（円柱）
        self.body_id = self.physics.create_cylinder(
            position=start_pos,
            radius=config.radius,
            height=config.height,
            mass=config.mass,
            color=np.array([0.2, 0.5, 0.9, 1.0]) if "0" in robot_id else np.array([0.9, 0.3, 0.2, 1.0]),
        )
        
        # 保持機構の位置（ロボットの前方にオフセット）
        self.gripper_offset = np.array([config.radius + 0.05, 0.0, 0.0])
        
    def get_position(self) -> np.ndarray:
        pos, _ = self.physics.get_body_pose(self.body_id)
        return pos
    
    def get_orientation_quat(self) -> np.ndarray:
        _, orn = self.physics.get_body_pose(self.body_id)
        return orn
    
    def get_yaw(self) -> float:
        _, orn = self.physics.get_body_pose(self.body_id)
        euler = p.getEulerFromQuaternion(orn)
        return euler[2]
    
    def get_velocity(self) -> np.ndarray:
        vel, _ = self.physics.get_body_velocity(self.body_id)
        return vel
    
    def get_angular_velocity(self) -> np.ndarray:
        _, ang = self.physics.get_body_velocity(self.body_id)
        return ang
    
    def get_gripper_world_position(self) -> np.ndarray:
        """保持機構のワールド座標を計算"""
        pos = self.get_position()
        yaw = self.get_yaw()
        rot = np.array([
            [np.cos(yaw), -np.sin(yaw)],
            [np.sin(yaw),  np.cos(yaw)],
        ])
        offset_2d = rot @ self.gripper_offset[:2]
        return pos + np.array([offset_2d[0], offset_2d[1], self.gripper_offset[2]])
    
    def apply_action(self, action: np.ndarray):
        """
        action: [vx, vy, omega, grip]
          vx, vy: ローカル座標系での移動速度
          omega: 旋回角速度
          grip: 0.0 or 1.0（保持行動）
        """
        vx_local = np.clip(action[0], -1.0, 1.0) * self.config.max_linear_speed
        vy_local = np.clip(action[1], -1.0, 1.0) * self.config.max_linear_speed
        omega = np.clip(action[2], -1.0, 1.0) * self.config.max_angular_speed
        grip_command = action[3] > 0.5
        
        # ローカル速度をワールド座標系に変換
        yaw = self.get_yaw()
        vx_world = vx_local * np.cos(yaw) - vy_local * np.sin(yaw)
        vy_world = vx_local * np.sin(yaw) + vy_local * np.cos(yaw)
        
        # 速度制御を適用
        self.physics.apply_velocity_control(
            self.body_id,
            np.array([vx_world, vy_world, 0.0]),
            np.array([0.0, 0.0, omega]),
        )
        
        self.grip_state = grip_command
        
    def get_camera_observation(self) -> np.ndarray:
        """カメラ画像を取得"""
        pos = self.get_position()
        yaw = self.get_yaw()
        
        # カメラ位置（ロボットの頭上前方）
        cam_offset = np.array(self.config.camera_offset)
        cam_pos = pos + np.array([
            cam_offset[0] * np.cos(yaw) - cam_offset[1] * np.sin(yaw),
            cam_offset[0] * np.sin(yaw) + cam_offset[1] * np.cos(yaw),
            cam_offset[2],
        ])
        
        # カメラの注視点（前方）
        target_distance = 5.0
        target_pos = pos + np.array([
            target_distance * np.cos(yaw),
            target_distance * np.sin(yaw),
            0.3,
        ])
        
        up_vector = np.array([0.0, 0.0, 1.0])
        
        return self.physics.get_camera_image(
            camera_pos=cam_pos,
            target_pos=target_pos,
            up_vector=up_vector,
            width=self.config.camera_width,
            height=self.config.camera_height,
            fov=self.config.camera_fov,
            near=self.config.camera_near,
            far=self.config.camera_far,
        )
    
    def reset(self, position: np.ndarray, yaw: float):
        """ロボットを初期位置にリセット"""
        orn = p.getQuaternionFromEuler([0, 0, yaw])
        p.resetBasePositionAndOrientation(
            self.body_id, position, orn,
            physicsClientId=self.physics.client_id,
        )
        p.resetBaseVelocity(
            self.body_id,
            linearVelocity=[0, 0, 0],
            angularVelocity=[0, 0, 0],
            physicsClientId=self.physics.client_id,
        )
        self.grip_state = False
        self.grip_constraint_id = -1
        
    def check_collision_with(self, other_body_id: int) -> bool:
        """他の剛体との接触判定"""
        contacts = self.physics.get_contact_points(self.body_id, other_body_id)
        return len(contacts) > 0

# coop_transport/map_generator.py
"""マップ生成モジュール"""

import random
from typing import List, Tuple

import numpy as np


class MapGenerator:
    """プロシージャルマップ生成器"""
    
    def __init__(self, config):
        self.config = config
        
    def generate(self, seed: int = None) -> dict:
        """
        マップを生成して各要素の位置情報を返す
        Returns:
            {
                "robot_0_pos": [x, y, z],
                "robot_1_pos": [x, y, z],
                "robot_0_yaw": float,
                "robot_1_yaw": float,
                "cargo_pos": [x, y, z],
                "goal_pos": [x, y, z],
                "walls": List[Tuple[pos, size]],
                "obstacles": List[Tuple[pos, size]],
            }
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            
        path_width = self.config.path_width
        corridor_length = self.config.corridor_length
        
        # シンプルなL字型経路を生成
        # スタート地点
        start_x, start_y = 0.0, 0.0
        
        # ロボット初期位置（荷物の左右）
        cargo_x = corridor_length / 2
        cargo_y = 0.0
        
        robot_0_pos = np.array([cargo_x - 1.0, cargo_y, 0.5])
        robot_1_pos = np.array([cargo_x + 1.0, cargo_y, 0.5])
        robot_0_yaw = 0.0  # +x方向を向く
        robot_1_yaw = np.pi  # -x方向を向く
        
        # 荷物位置
        cargo_pos = np.array([cargo_x, cargo_y, 0.25])
        
        # ゴール位置（L字の曲がり角の先）
        goal_x = corridor_length
        goal_y = corridor_length / 2
        goal_pos = np.array([goal_x, goal_y, 0.0])
        
        # 壁の生成（L字型通路の境界）
        walls = self._generate_l_shape_walls(
            start_x, start_y, corridor_length, path_width
        )
        
        # 障害物の配置
        obstacles = self._generate_obstacles(
            corridor_length, path_width, walls
        )
        
        return {
            "robot_0_pos": robot_0_pos,
            "robot_1_pos": robot_1_pos,
            "robot_0_yaw": robot_0_yaw,
            "robot_1_yaw": robot_1_yaw,
            "cargo_pos": cargo_pos,
            "goal_pos": goal_pos,
            "walls": walls,
            "obstacles": obstacles,
        }
        
    def _generate_l_shape_walls(
        self,
        start_x: float,
        start_y: float,
        length: float,
        width: float,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """L字型通路の壁を生成"""
        walls = []
        hw = width / 2  # 半幅
        wall_height = 1.0
        wall_thickness = 0.2
        
        # 直線区間（x方向）の壁
        seg1_length = length
        walls.append((
            np.array([start_x + seg1_length / 2, start_y + hw + wall_thickness / 2, wall_height / 2]),
            np.array([seg1_length + wall_thickness * 2, wall_thickness, wall_height]),
        ))
        walls.append((
            np.array([start_x + seg1_length / 2, start_y - hw - wall_thickness / 2, wall_height / 2]),
            np.array([seg1_length + wall_thickness * 2, wall_thickness, wall_height]),
        ))
        
        # 曲がり角の壁（閉じる）
        corner_x = start_x + length
        walls.append((
            np.array([corner_x + hw + wall_thickness / 2, start_y + hw / 2, wall_height / 2]),
            np.array([wall_thickness, hw * 2 + wall_thickness, wall_height]),
        ))
        
        # 直線区間2（y方向）の壁
        seg2_length = length / 2
        walls.append((
            np.array([corner_x + hw + wall_thickness / 2, start_y + seg2_length / 2, wall_height / 2]),
            np.array([wall_thickness, seg2_length, wall_height]),
        ))
        walls.append((
            np.array([corner_x - hw - wall_thickness / 2, start_y + seg2_length / 2, wall_height / 2]),
            np.array([wall_thickness, seg2_length, wall_height]),
        ))
        
        return walls
        
    def _generate_obstacles(
        self,
        corridor_length: float,
        path_width: float,
        walls: list,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """通路内に障害物を配置"""
        obstacles = []
        num = self.config.num_obstacles
        
        for _ in range(num):
            # 通路内のランダム位置
            x = np.random.uniform(2.0, corridor_length - 1.0)
            y = np.random.uniform(-path_width / 4, path_width / 4)
            
            size = np.array([
                np.random.uniform(0.3, 0.8),
                np.random.uniform(0.3, 0.8),
                np.random.uniform(0.5, 1.0),
            ])
            
            pos = np.array([x, y, size[2] / 2])
            
            # 壁と重ならないか簡易チェック
            valid = True
            for wall_pos, wall_size in walls:
                if (abs(pos[0] - wall_pos[0]) < (size[0] + wall_size[0]) / 2 and
                    abs(pos[1] - wall_pos[1]) < (size[1] + wall_size[1]) / 2):
                    valid = False
                    break
                    
            if valid:
                obstacles.append((pos, size))
                
        return obstacles

# coop_transport/observation.py
"""観測ビルダー"""

import numpy as np


class ObservationBuilder:
    """各エージェントの観測を構築"""
    
    def __init__(self, config):
        self.config = config
        
    def build(self, agent_id: str, robots: dict, cargo, goal) -> dict:
        """
        指定エージェントの観測を返す
        Returns:
            {
                "visual": np.ndarray (H, W, 3),
                "vector": np.ndarray (D,),
            }
        """
        robot = robots[agent_id]
        partner_id = "agent_1" if agent_id == "agent_0" else "agent_0"
        partner = robots[partner_id]
        
        # 視覚情報
        visual_obs = robot.get_camera_observation()
        
        # ベクトル情報の構築
        vector_obs = self._build_vector_obs(robot, partner, cargo, goal)
        
        return {
            "visual": visual_obs,
            "vector": vector_obs,
        }
        
    def _build_vector_obs(
        self,
        robot,
        partner,
        cargo,
        goal,
    ) -> np.ndarray:
        """ベクトル観測を構築"""
        obs = []
        
        # 自ロボット情報
        self_pos = robot.get_position()
        self_yaw = robot.get_yaw()
        self_vel = robot.get_velocity()
        self_ang = robot.get_angular_velocity()
        
        obs.extend(self_pos[:2])  # x, y
        obs.append(np.sin(self_yaw))
        obs.append(np.cos(self_yaw))
        obs.extend(self_vel[:2])
        obs.append(self_ang[2])  # yaw角速度
        
        # 相手ロボットの相対情報
        partner_pos = partner.get_position()
        partner_yaw = partner.get_yaw()
        rel_pos = partner_pos[:2] - self_pos[:2]
        
        # 自ロボット座標系に変換
        cos_yaw = np.cos(-self_yaw)
        sin_yaw = np.sin(-self_yaw)
        rel_local_x = cos_yaw * rel_pos[0] - sin_yaw * rel_pos[1]
        rel_local_y = sin_yaw * rel_pos[0] + cos_yaw * rel_pos[1]
        
        obs.append(rel_local_x)
        obs.append(rel_local_y)
        obs.append(np.sin(partner_yaw - self_yaw))
        obs.append(np.cos(partner_yaw - self_yaw))
        obs.append(float(partner.grip_state))
        
        # 荷物の相対情報
        cargo_pos = cargo.get_position()
        cargo_rel = cargo_pos[:2] - self_pos[:2]
        cargo_local_x = cos_yaw * cargo_rel[0] - sin_yaw * cargo_rel[1]
        cargo_local_y = sin_yaw * cargo_rel[0] + cos_yaw * cargo_rel[1]
        
        obs.append(cargo_local_x)
        obs.append(cargo_local_y)
        obs.append(float(cargo.is_held))
        obs.append(float(len(cargo.constraints)))  # 保持しているロボット数
        
        # ゴールの相対情報
        goal_pos = goal.get_position()
        goal_rel = goal_pos[:2] - self_pos[:2]
        goal_local_x = cos_yaw * goal_rel[0] - sin_yaw * goal_rel[1]
        goal_local_y = sin_yaw * goal_rel[0] + cos_yaw * goal_rel[1]
        
        obs.append(goal_local_x)
        obs.append(goal_local_y)
        
        # 自ロボットのグリップ状態
        obs.append(float(robot.grip_state))
        
        return np.array(obs, dtype=np.float32)

# coop_transport/env.py
"""メイン環境クラス（PettingZoo ParallelEnv互換）"""

from typing import Dict, Optional

import gymnasium
import numpy as np
from gymnasium import spaces

try:
    from pettingzoo import ParallelEnv
except ImportError:
    # PettingZooがない場合のフォールバック
    ParallelEnv = object

from .cargo import Cargo
from .config import EnvConfig, load_config
from .goal import GoalZone
from .map_generator import MapGenerator
from .observation import ObservationBuilder
from .physics import PhysicsEngine
from .reward import RewardCalculator
from .robot import Robot
from .termination import TerminationManager

try:
    import pybullet as p
except ImportError:
    p = None


class CooperativeTransportEnv(ParallelEnv):
    """
    2台の歩行ロボットによる協調搬送環境
    PettingZoo ParallelEnv APIに準拠
    """
    
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "coop_transport_v0",
        "is_parallelizable": True,
    }
    
    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        
        self.config = config or load_config()
        if render_mode is not None:
            self.config.render_mode = render_mode
            
        self.possible_agents = ["agent_0", "agent_1"]
        self.agents = []
        
        # 各モジュールの初期化
        self.physics = PhysicsEngine(self.config.physics)
        self.map_gen = MapGenerator(self.config.map)
        self.reward_calc = RewardCalculator(self.config.rewards)
        self.obs_builder = ObservationBuilder(self.config.observation if hasattr(self.config, "observation") else None)
        self.term_manager = TerminationManager(self.config)
        
        # 環境オブジェクト
        self.robots: Dict[str, Robot] = {}
        self.cargo: Optional[Cargo] = None
        self.goal: Optional[GoalZone] = None
        self.wall_ids = []
        self.obstacle_ids = []
        
        # 状態変数
        self.step_count = 0
        self.prev_cargo_pos = np.zeros(3)
        self.episode_rewards = {agent: 0.0 for agent in self.possible_agents}
        
        # 観測・行動空間の定義
        self._setup_spaces()
        
    def _setup_spaces(self):
        """観測・行動空間を設定"""
        # 行動空間: [vx, vy, omega, grip]
        self.action_spaces = {
            agent: spaces.Box(
                low=np.array([-1.0, -1.0, -1.0, 0.0]),
                high=np.array([1.0, 1.0, 1.0, 1.0]),
                dtype=np.float32,
            )
            for agent in self.possible_agents
        }
        
        # 観測空間
        robot_cfg = self.config.robot
        self.observation_spaces = {
            agent: spaces.Dict({
                "visual": spaces.Box(
                    low=0, high=255,
                    shape=(robot_cfg.camera_height, robot_cfg.camera_width, 3),
                    dtype=np.uint8,
                ),
                "vector": spaces.Box(
                    low=-np.inf, high=np.inf,
                    shape=(20,),  # ベクトル観測の次元数
                    dtype=np.float32,
                ),
            })
            for agent in self.possible_agents
        }
        
    @property
    def observation_space(self):
        return self.observation_spaces["agent_0"]
        
    @property
    def action_space(self):
        return self.action_spaces["agent_0"]
        
    def reset(self, seed: Optional[int] = None, options=None):
        """環境をリセット"""
        if seed is not None:
            self.config.seed = seed
            
        # 物理エンジンの初期化
        if self.physics.client_id is None:
            self.physics.connect(self.config.render_mode)
        else:
            self.physics.reset()
            self.physics.connect(self.config.render_mode)
            
        # マップ生成
        map_data = self.map_gen.generate(seed=self.config.seed)
        
        # 壁の生成
        self._build_walls(map_data["walls"])
        
        # 障害物の生成
        self._build_obstacles(map_data["obstacles"])
        
        # ロボットの生成
        self.robots = {
            "agent_0": Robot(
                "agent_0",
                map_data["robot_0_pos"],
                map_data["robot_0_yaw"],
                self.config.robot,
                self.physics,
            ),
            "agent_1": Robot(
                "agent_1",
                map_data["robot_1_pos"],
                map_data["robot_1_yaw"],
                self.config.robot,
                self.physics,
            ),
        }
        
        # 荷物の生成
        self.cargo = Cargo(
            map_data["cargo_pos"],
            self.config.cargo,
            self.physics,
        )
        
        # ゴールの生成
        self.goal = GoalZone(
            map_data["goal_pos"],
            np.array([2.0, 2.0, 0.1]),
            self.physics,
        )
        
        # 状態変数の初期化
        self.step_count = 0
        self.prev_cargo_pos = self.cargo.get_position().copy()
        self.episode_rewards = {agent: 0.0 for agent in self.possible_agents}
        self.agents = self.possible_agents[:]
        
        # 初期観測を返す
        observations = {
            agent: self.obs_builder.build(agent, self.robots, self.cargo, self.goal)
            for agent in self.agents
        }
        
        infos = {agent: {} for agent in self.agents}
        
        return observations, infos
        
    def step(self, actions: Dict[str, np.ndarray]):
        """1ステップ進める"""
        self.step_count += 1
        
        # 行動を適用
        for agent_id, robot in self.robots.items():
            if agent_id in actions:
                robot.apply_action(actions[agent_id])
                
        # 荷物の保持状態を更新
        self.cargo.update_grip_status(self.robots)
        
        # 物理シミュレーションを進める
        self.physics.step_simulation()
        
        # 観測を構築
        observations = {
            agent: self.obs_builder.build(agent, self.robots, self.cargo, self.goal)
            for agent in self.agents
        }
        
        # 衝突判定
        collision_flags = self._check_collisions()
        
        # 報酬を計算
        curr_cargo_pos = self.cargo.get_position()
        rewards = self.reward_calc.compute_all(
            self.robots,
            self.cargo,
            self.goal,
            self.prev_cargo_pos,
            self.step_count,
            collision_flags,
        )
        
        for agent_id, r in rewards.items():
            self.episode_rewards[agent_id] += r
            
        self.prev_cargo_pos = curr_cargo_pos.copy()
        
        # 終了判定
        terminations, truncations, infos = self.term_manager.check_all(
            self.cargo,
            self.goal,
            self.robots,
            self.step_count,
        )
        
        # ゴール達成時の追加報酬
        if any(t for t in terminations.values()):
            if infos.get("agent_0", {}).get("result") == "success":
                for agent_id in self.agents:
                    rewards[agent_id] += self.reward_calc.compute_goal_reward()
                    
        # エージェントリストの更新
        if any(terminations.values()) or any(truncations.values()):
            self.agents = []
            
        return observations, rewards, terminations, truncations, infos
        
    def render(self):
        """レンダリング（PyBullet GUIモード時は自動）"""
        if self.config.render_mode == "rgb_array":
            # 俯瞰カメラからの画像を返す
            return self._get_overhead_image()
        return None
        
    def _get_overhead_image(self):
        """俯瞰画像を取得"""
        if self.cargo is None:
            return None
        center = self.cargo.get_position()
        return self.physics.get_camera_image(
            camera_pos=center + np.array([0, 0, 15]),
            target_pos=center,
            up_vector=np.array([0, 1, 0]),
            width=640,
            height=480,
            fov=60,
            near=0.1,
            far=50,
        )
        
    def _check_collisions(self) -> Dict[str, dict]:
        """衝突判定を実行"""
        flags = {}
        
        for agent_id, robot in self.robots.items():
            agent_flags = {"wall": False, "obstacle": False, "partner": False}
            
            # 壁との衝突
            for wall_id in self.wall_ids:
                if robot.check_collision_with(wall_id):
                    agent_flags["wall"] = True
                    break
                    
            # 障害物との衝突
            for obs_id in self.obstacle_ids:
                if robot.check_collision_with(obs_id):
                    agent_flags["obstacle"] = True
                    break
                    
            # 相手ロボットとの衝突
            partner_id = "agent_1" if agent_id == "agent_0" else "agent_0"
            if robot.check_collision_with(self.robots[partner_id].body_id):
                agent_flags["partner"] = True
                
            flags[agent_id] = agent_flags
            
        return flags
        
    def _build_walls(self, walls_data: list):
        """壁を構築"""
        self.wall_ids = []
        for pos, size in walls_data:
            wall_id = self.physics.create_box(
                position=pos,
                size=size,
                mass=0.0,
                color=np.array([0.4, 0.4, 0.4, 1.0]),
                static=True,
            )
            self.wall_ids.append(wall_id)
            
    def _build_obstacles(self, obstacles_data: list):
        """障害物を構築"""
        self.obstacle_ids = []
        for pos, size in obstacles_data:
            obs_id = self.physics.create_box(
                position=pos,
                size=size,
                mass=0.0,
                color=np.array([0.6, 0.3, 0.1, 1.0]),
                static=True,
            )
            self.obstacle_ids.append(obs_id)
            
    def close(self):
        """環境を終了"""
        self.physics.disconnect()
        
    def state(self):
        """環境の状態を返す（ centralized critic 用）"""
        return {
            "cargo_pos": self.cargo.get_position() if self.cargo else None,
            "cargo_held": self.cargo.is_held if self.cargo else False,
            "goal_pos": self.goal.get_position() if self.goal else None,
            "step_count": self.step_count,
        }

