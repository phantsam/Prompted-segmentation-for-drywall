from roboflow import Roboflow
rf = Roboflow(api_key="OOw7FUShoL8uuqFrpG7i")
project = rf.workspace("objectdetect-pu6rn").project("drywall-join-detect")
version = project.version(1)
dataset = version.download("coco")