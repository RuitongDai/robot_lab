"""Articulation configuration for the E1 Horse quadruped."""

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from robot_lab.assets import ROBOT_LAB_ASSETS_DIR

E1_HORSE_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=f"{ROBOT_LAB_ASSETS_DIR}/Robots/E1_horse24dof_0106/E1_24dof_0106.urdf",
        fix_base=False,
        merge_fixed_joints=False,
        collision_from_visuals=False,
        collision_type="Convex Hull",
        activate_contact_sensors=True,
        run_asset_transformer=True,
        run_multi_physics_conversion=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
        # The articulation actuators supply the runtime PD gains.
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # The foot collision meshes start about 5 mm above a flat floor.
        pos=(0.0, 0.0, 0.722),
        joint_pos={
            "(Front|After)_roll_joint": 0.0,
            "[FR][LR]_thigh_joint": -0.275,
            "[FR]L_hip_roll_joint": 0.20,
            "[FR]R_hip_roll_joint": -0.20,
            "[FR][LR]_hip_yaw_joint": 0.0,
            "[FR][LR]_knee_joint": 0.55,
            "[FR][LR]_ankle_pitch_joint": -0.275,
            # Counteract the roll introduced by spreading the hips.
            "[FR]L_ankle_roll_joint": -0.20,
            "[FR]R_ankle_roll_joint": 0.20,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # Effort and velocity limits come from the URDF. PD gains are initial simulation values.
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=["[FR][LR]_(thigh|hip_roll|hip_yaw|knee)_joint"],
            joint_effort_limit={"[FR][LR]_thigh_joint": 60.0, "[FR][LR]_(hip_roll|hip_yaw|knee)_joint": 36.0},
            joint_velocity_limit={"[FR][LR]_thigh_joint": 18.85, "[FR][LR]_(hip_roll|hip_yaw|knee)_joint": 10.47},
            stiffness={
                "[FR][LR]_thigh_joint": 125.0,
                "[FR][LR]_hip_roll_joint": 95.0,
                "[FR][LR]_hip_yaw_joint": 55.0,
                "[FR][LR]_knee_joint": 145.0,
            },
            damping={
                "[FR][LR]_thigh_joint": 6.0,
                "[FR][LR]_hip_roll_joint": 4.75,
                "[FR][LR]_hip_yaw_joint": 3.0,
                "[FR][LR]_knee_joint": 6.5,
            },
            friction=0.0,
        ),
        "ankles": ImplicitActuatorCfg(
            joint_names_expr=["[FR][LR]_ankle_(pitch|roll)_joint"],
            joint_effort_limit={"[FR][LR]_ankle_pitch_joint": 36.0, "[FR][LR]_ankle_roll_joint": 14.0},
            joint_velocity_limit={"[FR][LR]_ankle_pitch_joint": 10.47, "[FR][LR]_ankle_roll_joint": 27.28},
            stiffness={"[FR][LR]_ankle_pitch_joint": 85.0, "[FR][LR]_ankle_roll_joint": 48.0},
            damping={"[FR][LR]_ankle_pitch_joint": 4.0, "[FR][LR]_ankle_roll_joint": 2.5},
            friction=0.0,
        ),
        "torso": ImplicitActuatorCfg(
            joint_names_expr=["Front_roll_joint", "After_roll_joint"],
            joint_effort_limit=14.0,
            joint_velocity_limit=27.28,
            stiffness=85.0,
            damping=4.75,
            friction=0.0,
        ),
    },
)
