from setuptools import setup

package_name = "lekiwi_teleop"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="Keyboard teleop and episode recorder for the LeKiwi Isaac Sim setup",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "keyboard_teleop = lekiwi_teleop.keyboard_teleop:main",
            "episode_recorder = lekiwi_teleop.episode_recorder:main",
        ],
    },
)
