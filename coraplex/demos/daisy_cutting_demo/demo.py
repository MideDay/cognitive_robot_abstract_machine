#! /usr/bin/env python3
"""
DAiSy slices bread and mixes it in a bowl, taking each knife from its holder and putting
it back. :class:`~coraplex.griplink_grippers.RealDAiSyPlanExecutor` drives the real
DAiSy; the default is a kinematic simulation shown in RViz. The ``iai_objects`` package
has to be built in the workspace, since it holds the knife, bread and bowl meshes.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from math import pi
from pathlib import Path

from coraplex.datastructures.enums import CuttingTechnique
from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor, PlanExecutor
from coraplex.robot_plans.actions.composite.tool_based import (
    CuttingAction,
    MixingAction,
)
from coraplex.robot_plans.actions.composite.tool_paths import (
    ToolPath,
    build_container_path,
    build_cutting_path,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.statechart import Statechart
from experiments.tool_based_actions.simple_demo.demo_world import (
    BOWL_COLOR,
    BREAD_COLOR,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Bread,
    CuttingKnife,
    ToolWithHandle,
    Whisk,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.world_entity import Body

# %% The scene


class SceneFile(StrEnum):
    """
    The meshes the scene is built from.
    """

    TOOL_HOLDER = str(Path(__file__).parent / "resources" / "tool_holder.stl")
    """
    A holder a knife stands in blade-down.
    """

    KNIFE = "package://iai_objects/objects/big-knife.stl"
    """
    The knife both tools are made from.
    """

    BREAD = "package://iai_objects/objects/bread.stl"
    """
    The loaf that is sliced.
    """

    BOWL = "package://iai_objects/objects/bowl.stl"
    """
    The bowl the bread is put in and mixed.
    """


class SceneBody(StrEnum):
    """
    The names of the scene's bodies.
    """

    KNIFE_HOLDER = "knife_holder"
    """
    The holder the cutting knife stands in.
    """

    MIXING_TOOL_HOLDER = "mixing_tool_holder"
    """
    The holder the mixing knife stands in.
    """

    KNIFE = "knife"
    """
    The knife that slices the bread.
    """

    KNIFE_TOOL_FRAME = "knife_end_effector"
    """
    The cutting knife's tool frame: a :class:`ToolWithHandle` acts through the body
    named after its root with the suffix ``_end_effector``.
    """

    MIXING_TOOL = "mixing_tool"
    """
    The knife that mixes the bowl's contents.
    """

    MIXING_TOOL_FRAME = "mixing_tool_end_effector"
    """
    The mixing tool's tool frame, named the way :attr:`KNIFE_TOOL_FRAME` is.
    """

    BREAD = "bread"
    """
    The loaf that is sliced, which also marks whether the scene was already populated.
    """

    BOWL = "bowl"
    """
    The bowl the bread is put in and mixed.
    """


@dataclass(kw_only=True)
class ToolHolder:
    """
    A holder standing on DAiSy's table, with a knife standing blade-down in it.
    """

    name: SceneBody
    """
    The name of the holder's body.
    """

    x: float
    """
    Position of the holder along the x axis of DAiSy's table.
    """

    y: float
    """
    Position of the holder along the y axis of DAiSy's table.
    """

    table_top_height: float = 0.608
    """
    Height of the table top the holder stands on.
    """

    knife_height: float = 0.02 + 0.184
    """
    Height of the knife's origin above the holder's origin: the holder floor plus the
    distance from the knife's origin to its tip.
    """

    knife_centering_offset: float = -0.0045
    """
    Shift along the table's x axis that centres the blade, whose height is not symmetric
    about the knife's origin, in the holder opening.
    """

    @property
    def specification(self) -> BodySpecification:
        """
        The holder's body, standing on the table top.
        """
        return BodySpecification.mesh(
            name=self.name,
            filename=SceneFile.TOOL_HOLDER,
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=self.x, y=self.y, z=self.table_top_height
            ),
        )

    @property
    def holder_T_knife(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        The pose of a knife standing blade-down in this holder, relative to the holder.
        """
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=self.knife_centering_offset, z=self.knife_height, pitch=pi / 2, yaw=pi
        )

    def knife_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :param world: The world holding this holder's body.
        :return: :attr:`holder_T_knife`, relative to this holder's body in ``world``.
        """
        return self.holder_T_knife.copy_with_new_reference_frames(
            new_reference_frame=world.get_body_by_name(name=self.name),
            new_child_frame=None,
        ).pose


# %% The demonstration


@dataclass(kw_only=True)
class DaisyCuttingDemonstration(RobotDemonstration):
    """
    DAiSy slices bread with a knife, puts the bread into a bowl and mixes it there with
    a second knife, taking each knife from its holder and putting it back afterwards.

    The second knife stands in for a whisk: like a whisk it mixes pointing straight down.
    """

    used_robot: type[AbstractRobot] = DAiSy
    """
    The robot that performs the plan, with a knife in its right gripper and the bread in
    its left.
    """

    ros_node_name: str = "daisy_cutting_demo"
    """
    The name of the node a real run registers.
    """

    simulation_time_per_action: timedelta | None = timedelta(seconds=300)
    """
    The simulated time every action adds to the time the whole run may take.
    """

    bread: SemanticAnnotationWithRootSpecification = field(
        default_factory=lambda: SemanticAnnotationWithRootSpecification(
            name=SceneBody.BREAD,
            semantic_annotation_type=Bread,
            root_specification=BodySpecification.mesh(
                name=SceneBody.BREAD,
                filename=SceneFile.BREAD,
                color=BREAD_COLOR,
                parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                    pos_x=0.37,
                    pos_y=0.45,
                    pos_z=0.655,
                    quat_w=0.707,
                    quat_x=0,
                    quat_y=0,
                    quat_z=-0.707,
                ),
            ),
        )
    )
    """
    The loaf that is sliced, lying on the table.
    """

    bowl: SemanticAnnotationWithRootSpecification = field(
        default_factory=lambda: SemanticAnnotationWithRootSpecification(
            name=SceneBody.BOWL,
            semantic_annotation_type=Bowl,
            root_specification=BodySpecification.mesh(
                name=SceneBody.BOWL,
                filename=SceneFile.BOWL,
                color=BOWL_COLOR,
                parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.37, y=0.75, z=0.658
                ),
            ),
        )
    )
    """
    The bowl the bread is put in and mixed, standing on the table.
    """

    knife_holder: ToolHolder = field(
        default_factory=lambda: ToolHolder(name=SceneBody.KNIFE_HOLDER, x=0.55, y=0.30)
    )
    """
    The holder the cutting knife stands in.
    """

    mixing_tool_holder: ToolHolder = field(
        default_factory=lambda: ToolHolder(
            name=SceneBody.MIXING_TOOL_HOLDER, x=0.55, y=0.40
        )
    )
    """
    The holder the mixing knife stands in.
    """

    knife_tool_frame_along_blade: float = 0.1
    """
    Where the cutting knife's tool frame lies, measured from its origin along the blade.
    """

    mixing_tool_frame_along_blade: float = 0.15
    """
    Where the mixing knife's tool frame lies, measured from its origin along the blade,
    close enough to the tip that the blade stays above the bowl's floor while mixing.
    """

    knife_grasp_along_blade: float = -0.08
    """
    Where the fingers meet a knife's handle, measured from the knife's origin along the
    blade.
    """

    knife_grasp_across_blade: float = 0.0
    """
    Where the fingers meet a knife's handle, measured from the knife's origin along the
    blade's height.
    """

    knife_lift_height: float = 0.15
    """
    How far a knife rises above its holder when it is taken out or put back.
    """

    knife_approach_speed: float = 0.05
    """
    How fast, in m/s, the gripper moves towards a knife's handle before it grasps it.
    """

    cutting_technique: CuttingTechnique = CuttingTechnique.SLICE
    """
    How the bread is cut.
    """

    number_of_cuts: int = 3
    """
    How many cuts are made along the bread's local x axis.
    """

    slice_thickness: float = 0.03
    """
    Thickness of every slice.
    """

    pre_cut_height: float = 0.10
    """
    How far above the start of the cut the knife waits, already turned the way it cuts.
    """

    pre_mix_height: float = 0.10
    """
    How far above the start of the mixing path the mixing knife waits, before it is
    lowered into the bowl.
    """

    bread_height_above_bowl_origin: float = 0.08
    """
    Height above the bowl's origin the bread is put down at.
    """

    safe_left_arm_positions: dict[str, float] = field(
        default_factory=lambda: {
            "left_shoulder_pan_joint": -2.71,
            "left_shoulder_lift_joint": -1.01,
            "left_elbow_joint": -2.10,
            "left_wrist_1_joint": -1.59,
            "left_wrist_2_joint": 1.53,
            "left_wrist_3_joint": -4.23,
        }
    )
    """
    Joint positions that keep the left arm out of the right arm's way.
    """

    # %% Scene

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(
            objects=[
                self.knife_holder.specification,
                self.mixing_tool_holder.specification,
                self.bread,
                self.bowl,
            ]
        )

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(semantic_annotation_type=self.used_robot)

    def is_scene_populated(self, *, world: World) -> bool:
        return world.is_kinematic_structure_entity_in_world_by_name(
            name=SceneBody.BREAD
        )

    def populate_scene(self, *, world: World) -> None:
        """
        Stand the cutting knife and the mixing knife in their holders.
        """
        self._knife_specification(
            name=SceneBody.KNIFE,
            tool_type=CuttingKnife,
            holder=self.knife_holder,
            tool_frame_name=SceneBody.KNIFE_TOOL_FRAME,
            tool_frame_along_blade=self.knife_tool_frame_along_blade,
        ).spawn(world=world, parent=world.get_body_by_name(name=self.knife_holder.name))
        self._knife_specification(
            name=SceneBody.MIXING_TOOL,
            tool_type=Whisk,
            holder=self.mixing_tool_holder,
            tool_frame_name=SceneBody.MIXING_TOOL_FRAME,
            tool_frame_along_blade=self.mixing_tool_frame_along_blade,
        ).spawn(
            world=world,
            parent=world.get_body_by_name(name=self.mixing_tool_holder.name),
        )

    def _knife_specification(
        self,
        *,
        name: SceneBody,
        tool_type: type[ToolWithHandle],
        holder: ToolHolder,
        tool_frame_name: SceneBody,
        tool_frame_along_blade: float,
    ) -> SemanticAnnotationWithRootSpecification:
        """
        :param name: The name of the knife and of its body.
        :param tool_type: The tool the knife is used as.
        :param holder: The holder the knife stands in.
        :param tool_frame_name: The name of the knife's tool frame.
        :param tool_frame_along_blade: Where the tool frame lies, measured from the
            knife's origin along the blade.
        :return: The knife standing in ``holder``, relative to the holder.
        """
        return SemanticAnnotationWithRootSpecification(
            name=name,
            semantic_annotation_type=tool_type,
            root_specification=BodySpecification.mesh(
                name=name,
                filename=SceneFile.KNIFE,
                parent_T_self=holder.holder_T_knife,
                child_specifications=[
                    BodySpecification(
                        name=tool_frame_name,
                        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                            x=tool_frame_along_blade
                        ),
                    )
                ],
            ),
        )

    # %% Plan

    def build_context_extensions(self, *, world: World) -> list[ContextExtension]:
        return [
            RobotAccess(
                robot=world.get_semantic_annotations_by_type(
                    semantic_annotation_type=self.used_robot
                )[0]
            )
        ]

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Slice the bread with the cutting knife, put the knife back, move the bread into
        the bowl, and mix it there with the mixing knife before putting that back too.
        """
        world = context.world
        daisy = context.require_extension(extension_type=RobotAccess).robot
        [knife] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=CuttingKnife
        )
        [mixing_tool] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Whisk
        )
        [bread] = world.get_semantic_annotations_by_type(semantic_annotation_type=Bread)
        [bowl] = world.get_semantic_annotations_by_type(semantic_annotation_type=Bowl)
        pre_mix_pose = self._pre_mix_pose(world=world, bowl=bowl)
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=[daisy.right_arm]),
                    JointPositionList(
                        goal_state=self._safe_left_arm_state(world=world)
                    ),
                    PickUpAction(
                        grasp_candidate=self._knife_handle_grasp(knife=knife),
                        arm=daisy.right_arm,
                        retreat_distance=self.knife_lift_height,
                        pre_approach_cruise_linear_velocity=self.knife_approach_speed,
                    ),
                    CartesianPose(
                        kinematic_chain=KinematicChain(
                            root=daisy.root, tip=knife.get_tool_frame()
                        ),
                        goal_pose=self._pre_cut_pose(bread=bread),
                    ),
                    CuttingAction(
                        object_to_cut=bread.root,
                        arm=daisy.right_arm,
                        tool=knife,
                        technique=self.cutting_technique,
                        number_of_cuts_on_local_x_axis=self.number_of_cuts,
                        slice_thickness=self.slice_thickness,
                    ),
                    ParkArmsAction(arms=[daisy.right_arm]),
                    PlaceAction(
                        graspable=knife,
                        goal_pose=self.knife_holder.knife_pose(world=world),
                        arm=daisy.right_arm,
                        retreat_distance=self.knife_lift_height,
                    ),
                    ParkArmsAction(arms=[daisy.right_arm]),
                    PickUpAction(
                        grasp_candidate=GraspCandidate(
                            graspable=bread,
                            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                                pitch=pi / 2, yaw=pi, reference_frame=bread.root
                            ),
                        ),
                        arm=daisy.left_arm,
                    ),
                    PlaceAction(
                        graspable=bread,
                        goal_pose=Pose3Dimensional.from_xyz_rpy(
                            z=self.bread_height_above_bowl_origin,
                            reference_frame=bowl.root,
                        ),
                        arm=daisy.left_arm,
                    ),
                    JointPositionList(
                        goal_state=self._safe_left_arm_state(world=world)
                    ),
                    PickUpAction(
                        grasp_candidate=self._knife_handle_grasp(knife=mixing_tool),
                        arm=daisy.right_arm,
                        retreat_distance=self.knife_lift_height,
                        pre_approach_cruise_linear_velocity=self.knife_approach_speed,
                    ),
                    CartesianPose(
                        kinematic_chain=KinematicChain(
                            root=daisy.root, tip=mixing_tool.get_tool_frame()
                        ),
                        goal_pose=pre_mix_pose,
                    ),
                    MixingAction(
                        container=bowl.root, arm=daisy.right_arm, tool=mixing_tool
                    ),
                    CartesianPose(
                        kinematic_chain=KinematicChain(
                            root=daisy.root, tip=mixing_tool.get_tool_frame()
                        ),
                        goal_pose=pre_mix_pose,
                    ),
                    PlaceAction(
                        graspable=mixing_tool,
                        goal_pose=self.mixing_tool_holder.knife_pose(world=world),
                        arm=daisy.right_arm,
                        retreat_distance=self.knife_lift_height,
                    ),
                    ParkArmsAction(arms=[daisy.right_arm]),
                ]
            )
        )
        return statechart

    def _safe_left_arm_state(self, *, world: World) -> JointState:
        """
        :param world: The world holding DAiSy.
        :return: The left arm at :attr:`safe_left_arm_positions`.
        """
        return JointState(
            connections=[
                world.get_connection_by_name(name=joint_name)
                for joint_name in self.safe_left_arm_positions
            ],
            target_values=list(self.safe_left_arm_positions.values()),
        )

    def _knife_handle_grasp(self, *, knife: ToolWithHandle) -> GraspCandidate:
        """
        :param knife: A knife standing in its holder.
        :return: The grasp that takes the knife by its handle from behind.
        """
        return GraspCandidate(
            graspable=knife,
            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                x=self.knife_grasp_along_blade,
                z=self.knife_grasp_across_blade,
                pitch=pi / 2,
                reference_frame=knife.root,
            ),
        )

    def _pre_cut_pose(self, *, bread: Bread) -> Pose3Dimensional:
        """
        :param bread: The bread to cut.
        :return: Where the knife's tool frame waits, :attr:`pre_cut_height` above the
            start of the cut, with its x axis along the bread's y axis and its z axis
            pointing up.
        """
        cut_start = self._path_start(
            tool_path=build_cutting_path(
                food_body=bread.root,
                technique=self.cutting_technique,
                slice_thickness=self.slice_thickness,
                number_of_cuts_on_local_x_axis=self.number_of_cuts,
            ),
            path_body=bread.root,
        )
        return Pose3Dimensional.from_xyz_rpy(
            x=cut_start.x,
            y=cut_start.y,
            z=cut_start.z + self.pre_cut_height,
            yaw=pi / 2,
            reference_frame=bread.root,
        )

    def _pre_mix_pose(self, *, world: World, bowl: Bowl) -> Pose3Dimensional:
        """
        :param world: The world holding the bowl and the mixing tool holder.
        :param bowl: The bowl to mix in.
        :return: Where the mixing knife's tool frame waits, :attr:`pre_mix_height` above
            the start of the mixing path, blade down as it stands in its holder.
        """
        mix_start = world.transform(
            spatial_object=self._path_start(
                tool_path=build_container_path(container_body=bowl.root),
                path_body=bowl.root,
            ),
            target_frame=world.root,
        )
        mix_start.z += self.pre_mix_height
        return Pose3Dimensional(
            position=mix_start,
            orientation=world.transform(
                spatial_object=self.mixing_tool_holder.knife_pose(world=world),
                target_frame=world.root,
            ).orientation,
            reference_frame=world.root,
        )

    @staticmethod
    def _path_start(*, tool_path: ToolPath, path_body: Body) -> Point3Dimensional:
        """
        :param tool_path: A tool path laid out on ``path_body``.
        :param path_body: The body the tool path is laid out on.
        :return: The first point the tool is sent to, relative to ``path_body``.
        """
        _, points, _ = tool_path.sample(
            frame=HomogeneousTransformationMatrix3Dimensional()
        )
        return Point3Dimensional.from_iterable(
            data=points[0], reference_frame=path_body
        )


def main(
    *, executor_type: type[PlanExecutor] = KinematicallySimulatedPlanExecutor
) -> None:
    """
    Run the demonstration.

    :param executor_type: The executor running the plan, which decides whether it
        drives the real DAiSy or simulates it.
    """
    DaisyCuttingDemonstration(executor_type=executor_type).run()


if __name__ == "__main__":
    main()
