"""The five costmap classes and how A2D2's 55 classes map to them."""

import numpy as np

CLASSES = ("drivable", "non_drivable", "static_obstacle", "dynamic_obstacle", "background")
NAVIGATION = (0, 1, 2, 3)  # classes counted in navigation mIoU
IGNORE = 255

GROUPS = {
    "drivable": [
        "RD normal street", "Drivable cobblestone", "Parking area", "Zebra crossing",
        "Solid line", "Dashed line", "Painted driv. instr.", "Slow drive area", "Speed bumper",
    ],
    # Curbs and sidebars are edges of the road surface, so they belong here.
    "non_drivable": [
        "Non-drivable street", "RD restricted area", "Nature object", "Sidewalk",
        "Curbstone", "Sidebars",
    ],
    "static_obstacle": [
        "Traffic signal 1", "Traffic signal 2", "Traffic signal 3",
        "Traffic sign 1", "Traffic sign 2", "Traffic sign 3", "Irrelevant signs",
        "Road blocks", "Obstacles / trash", "Poles", "Grid structure", "Signal corpus",
        "Electronic traffic", "Traffic guide obj.", "Buildings",
    ],
    "dynamic_obstacle": [
        "Car 1", "Car 2", "Car 3", "Car 4", "Bicycle 1", "Bicycle 2", "Bicycle 3", "Bicycle 4",
        "Pedestrian 1", "Pedestrian 2", "Pedestrian 3", "Truck 1", "Truck 2", "Truck 3",
        "Small vehicles 1", "Small vehicles 2", "Small vehicles 3",
        "Utility vehicle 1", "Utility vehicle 2", "Tractor", "Animals",
    ],
    "background": ["Sky"],
}
IGNORED = {"Ego car", "Blurred area", "Rain dirt"}


def class_table(source_names):
    """Lookup table: A2D2 class number -> costmap class number (255 = ignore)."""
    target = {name: CLASSES.index(group) for group, names in GROUPS.items() for name in names}
    if set(source_names) != set(target) | IGNORED:
        raise ValueError("class list does not match the grouping")
    table = np.full(256, IGNORE, dtype=np.uint8)
    for number, name in enumerate(source_names):
        table[number] = target.get(name, IGNORE)
    return table
