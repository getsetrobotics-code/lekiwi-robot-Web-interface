from glob import glob

from setuptools import setup

name = "lekiwi_connector"
setup(
    name=name, version="0.1.0", packages=[name],
    data_files=[("share/ament_index/resource_index/packages", ["resource/" + name]),
                ("share/" + name, ["package.xml"]), ("share/" + name + "/launch", glob("launch/*"))],
    install_requires=["setuptools"], zip_safe=True, maintainer="user", maintainer_email="user@example.com",
    description="Connects the real LeKiwi to ROS 2 and to its Isaac Sim twin", license="Apache-2.0",
    entry_points={"console_scripts": ["bridge = lekiwi_connector.bridge:main",
                                      "keyboard = lekiwi_connector.keyboard:main"]},
)
