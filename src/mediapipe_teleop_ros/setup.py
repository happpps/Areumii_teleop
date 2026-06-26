from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'mediapipe_teleop_ros'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ys',
    maintainer_email='yshanzz24@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'pose_mapper_node = mediapipe_teleop_ros.pose_mapper_node:main',
            'pose_mapper_node_gripper = mediapipe_teleop_ros.pose_mapper_node_openarm_gripper:main',
            'vision_node = mediapipe_teleop_ros.vision_node:main',
            'vision_node_with_gripper = mediapipe_teleop_ros.vision_node_with_gripper:main',
            'mapper_node = mediapipe_teleop_ros.mapper_node:main',
            'moveit_target = mediapipe_teleop_ros.moveit_target:main',
            'mapper_node_openarm = mediapipe_teleop_ros.mapper_node_openarm:main',
            "mapper_node_openarm_gripper = mediapipe_teleop_ros.mapper_node_openarm_gripper:main",
            'moveit_target_openarm = mediapipe_teleop_ros.moveit_target_openarm:main',
            'areumii_arm_retarget_node = mediapipe_teleop_ros.areumii_arm_retarget_node:main',
        ],
    },
)
