from setuptools import setup

package_name = 'rccar_bringup'

setup(
    name=package_name,
    version='25.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Minsoo Kim',
    maintainer_email='minsoo.kim@rllab.snu.ac.kr',
    description='Bridge for rccar gym',
    license='TODO: License declaration',
    # tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'pid_control = rccar_bringup.project.IS_SNUAPEX.project.pid_control:main',
            "SNUAPEX_project1 = rccar_bringup.project.IS_SNUAPEX.project.SNUAPEX_project1:main",
            "SNUAPEX_project2 = rccar_bringup.project.IS_SNUAPEX.project.SNUAPEX_project2:main",
            "SNUAPEX_project3 = rccar_bringup.project.IS_SNUAPEX.project.SNUAPEX_project3:main"
        ],
    },
)
