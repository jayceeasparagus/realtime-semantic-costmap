from glob import glob

from setuptools import setup

name = "semantic_costmap_ros"
setup(
    name=name,
    version="0.1.0",
    packages=[name, "costmap"],
    package_dir={"costmap": "../../src/costmap"},  # the core, installed next to the node
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{name}"]),
        (f"share/{name}", ["package.xml"]),
        (f"share/{name}/config", glob("config/*.yaml")),
        (f"share/{name}/launch", glob("launch/*.py")),
    ],
    entry_points={"console_scripts": [f"costmap_node = {name}.node:main"]},
)
