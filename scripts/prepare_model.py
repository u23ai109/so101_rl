from pathlib import Path
import xml.etree.ElementTree as ET

asset_dir = Path("assets/so101")

# Load the original robot model
tree = ET.parse(asset_dir / "so101.xml")
root = tree.getroot()

# Configure physics timestep
root.find("option").set("timestep", "0.002")

# Add an explicit end-effector reference
gripper = root.find(".//body[@name='gripper']")
tip_geom = gripper.find("geom[@name='fixed_jaw_sph_tip1']")

ET.SubElement(
    gripper,
    "site",
    name="ee_tip",
    type="sphere",
    pos=tip_geom.get("pos"),
    size="0.004",
    rgba="1 0 0 1",
    group="1",
)

# Save modified robot model
ET.indent(tree, space="  ")
tree.write(asset_dir / "so101_rl.xml", encoding="unicode")

# Load original scene
scene_tree = ET.parse(asset_dir / "scene.xml")
scene = scene_tree.getroot()

# Include modified robot model
scene.find("include").set("file", "so101_rl.xml")

worldbody = scene.find("worldbody")

# Move the ground below the table
floor = worldbody.find("geom[@name='floor']")
floor.set("pos", "0 0 -0.6")

# Add tabletop
ET.SubElement(
    worldbody,
    "geom",
    name="table",
    type="box",
    pos="0.1 0 -0.025",
    size="0.45 0.4 0.025",
    rgba="0.55 0.45 0.35 1",
    friction="0.8 0.005 0.0001",
)

# Add non-colliding target visualization
ET.SubElement(
    worldbody,
    "site",
    name="target",
    type="sphere",
    pos="0.25 0 0.2",
    size="0.008",
    rgba="0 1 0 0.8",
    group="1",
)

# Save the modified scene
ET.indent(scene_tree, space="  ")
scene_tree.write(asset_dir / "scene_rl.xml", encoding="unicode")

print("Created so101_rl.xml")
print("Created scene_rl.xml")
