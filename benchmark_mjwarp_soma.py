"""A physics-only smoke benchmark for the bundled SOMA model in MuJoCo Warp."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    wp.config.kernel_cache_dir = r"E:\AI_cache\mjwarp"
    wp.init()
    path = Path(r"E:\training_resources\repos\ProtoMotions\protomotions\data\assets\mjcf\anatomic_soma.xml")
    xml = ET.parse(path).getroot()
    ET.SubElement(xml, "option", dict(timestep=str(1 / 960), iterations="30"))
    world = xml.find("worldbody")
    ET.SubElement(world, "geom", dict(name="probe_floor", type="plane", size="0 0 0.1"))
    world.find("body").set("pos", "0 0 1.10")
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    steps = 320
    with wp.ScopedDevice("cuda:0"):
        device_model = mjw.put_model(model)
        timings = []
        for worlds in ((1, 32, 128) if args.capture else (1, 32)):
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            device_data = mjw.put_data(model, data, nworld=worlds, nconmax=128, njmax=512)
            warm = perf_counter()
            mjw.step(device_model, device_data)
            wp.synchronize()
            warm_seconds = perf_counter() - warm
            if args.capture:
                substeps_per_graph = 16
                with wp.ScopedCapture(force_module_load=False) as capture:
                    for _ in range(substeps_per_graph):
                        mjw.step(device_model, device_data)
                start = perf_counter()
                for _ in range(steps // substeps_per_graph):
                    wp.capture_launch(capture.graph)
            else:
                start = perf_counter()
                for _ in range(steps):
                    mjw.step(device_model, device_data)
            wp.synchronize()
            gpu = perf_counter() - start
            states = device_data.qpos.numpy()
            assert states.shape == (worlds, model.nq) and np.isfinite(states).all()
            assert np.all(states[:, 2] < 1.09), "Gravity did not move the roots"
            # Start each CPU world from the same initial state and advance the
            # same number of substeps. One CPU thread steps worlds serially.
            cpu_data = [mujoco.MjData(model) for _ in range(worlds)]
            for state in cpu_data:
                mujoco.mj_step(model, state)
            start = perf_counter()
            for _ in range(steps):
                for state in cpu_data:
                    mujoco.mj_step(model, state)
            cpu = perf_counter() - start
            timings.append(dict(
                worlds=worlds, substeps=steps, gpu_seconds=gpu, cpu_serial_seconds=cpu,
                gpu_world_substeps_per_second=worlds * steps / gpu,
                cpu_serial_world_substeps_per_second=worlds * steps / cpu,
                first_gpu_step_seconds=warm_seconds,
                gpu_final_root_height_m=float(states[0, 2]),
                cpu_final_root_height_m=float(cpu_data[0].qpos[2]),
            ))
            print(timings[-1], flush=True)
        result = dict(benchmark="physics only, passive SOMA, no recovery policy",
                      device=str(wp.get_device().name), mujoco=mujoco.__version__,
                      graph_capture=args.capture,
                      warp=wp.__version__, results=timings)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
