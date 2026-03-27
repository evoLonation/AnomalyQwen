import os
import re

# Define placeholders for dataset paths
CAMBRIAN_737K = {
    "annotation_path": "PATH_TO_CAMBRIAN_737K_ANNOTATION",
    "data_path": "",
}

CAMBRIAN_737K_PACK = {
    "annotation_path": f"PATH_TO_CAMBRIAN_737K_ANNOTATION_PACKED",
    "data_path": f"",
}

MP_DOC = {
    "annotation_path": "PATH_TO_MP_DOC_ANNOTATION",
    "data_path": "PATH_TO_MP_DOC_DATA",
}

CLEVR_MC = {
    "annotation_path": "PATH_TO_CLEVR_MC_ANNOTATION",
    "data_path": "PATH_TO_CLEVR_MC_DATA",
}

VIDEOCHATGPT = {
    "annotation_path": "PATH_TO_VIDEOCHATGPT_ANNOTATION",
    "data_path": "PATH_TO_VIDEOCHATGPT_DATA",
}


# Anomaly-OV dataset defaults.
# You can override these by environment variables:
# - ANOMALY_OV_ANN_ROOT: directory containing the 6 json annotation files
# - ANOMALY_OV_DATA_ROOT: root directory containing image folders (e.g., bmad/, mvtec_anomaly_detection/, webad/)
ANOMALY_OV_ANN_ROOT = os.environ.get(
    "ANOMALY_OV_ANN_ROOT", "/root/zhaozy/AnomalyOV_data/jsons"
)
ANOMALY_OV_DATA_ROOT = os.environ.get("ANOMALY_OV_DATA_ROOT", "/root/zhaozy/AnomalyOV_data/images")

ANOMALY_OV_SHAPENET = {
    "annotation_path": f"{ANOMALY_OV_ANN_ROOT}/anomaly_shapenet_zero_shot2.json",
    "data_path": ANOMALY_OV_DATA_ROOT,
}

ANOMALY_OV_BMAD = {
    "annotation_path": f"{ANOMALY_OV_ANN_ROOT}/bmad_zero_shot.json",
    "data_path": ANOMALY_OV_DATA_ROOT,
}

ANOMALY_OV_MVTEC = {
    "annotation_path": f"{ANOMALY_OV_ANN_ROOT}/mvtec_zero_shot.json",
    "data_path": ANOMALY_OV_DATA_ROOT,
}

ANOMALY_OV_MVTEC3D = {
    "annotation_path": f"{ANOMALY_OV_ANN_ROOT}/mvtec3d_zero_shot2.json",
    "data_path": ANOMALY_OV_DATA_ROOT,
}

ANOMALY_OV_REAL3D = {
    "annotation_path": f"{ANOMALY_OV_ANN_ROOT}/real3d_zero_shot2.json",
    "data_path": ANOMALY_OV_DATA_ROOT,
}

ANOMALY_OV_WEBAD = {
    "annotation_path": f"{ANOMALY_OV_ANN_ROOT}/webad_processed.json",
    "data_path": ANOMALY_OV_DATA_ROOT,
}

data_dict = {
    "cambrian_737k": CAMBRIAN_737K,
    "cambrian_737k_pack": CAMBRIAN_737K_PACK,
    "mp_doc": MP_DOC,
    "clevr_mc": CLEVR_MC,
    "videochatgpt": VIDEOCHATGPT,
    "anomalyov_shapenet": ANOMALY_OV_SHAPENET,
    "anomalyov_bmad": ANOMALY_OV_BMAD,
    "anomalyov_mvtec": ANOMALY_OV_MVTEC,
    "anomalyov_mvtec3d": ANOMALY_OV_MVTEC3D,
    "anomalyov_real3d": ANOMALY_OV_REAL3D,
    "anomalyov_webad": ANOMALY_OV_WEBAD,
}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list


if __name__ == "__main__":
    dataset_names = ["cambrian_737k"]
    configs = data_list(dataset_names)
    for config in configs:
        print(config)
