import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Sequence

import numpy as np
import pytest

STEER = Path(__file__).resolve().parents[1] / "SteerSimplerEnv"


def policy_method(name):
    """A method of the steering policy, without importing vLLM"""
    plt = pytest.importorskip("matplotlib.pyplot")
    tree = ast.parse((STEER / "molmoact_model_test.py").read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(np=np, plt=plt, Sequence=Sequence)
    exec(compile(ast.Module([method], []), name, "exec"), namespace)
    return namespace[name]


def test_an_episode_ends_with_its_action_plot(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    image = np.zeros((48, 64, 3), np.uint8)
    simulator = SimpleNamespace(is_final_subtask=lambda: True, get_language_instruction=lambda: "put the spoon on the towel")
    env = SimpleNamespace(
        unwrapped=simulator, reset=lambda options: (None, {}), step=lambda action: (None, 0.0, True, True, {}))
    stubs = {
        "transforms3d.euler": dict(quat2euler=lambda quat: (0.0, 0.0, 0.0)),
        "simpler_env.utils.env.env_builder": dict(build_maniskill2_env=lambda *a, **k: env, get_robot_control_mode=None),
        "simpler_env.utils.env.observation_utils": dict(get_image_from_maniskill2_obs_dict=lambda *a, **k: image),
        "simpler_env.utils.visualization": dict(write_video=lambda *a, **k: None),
        "simpler_env.utils.traj_interface": dict(RemoteTrajServer=lambda port: None),
    }
    for name, content in stubs.items():
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            monkeypatch.setitem(sys.modules, ".".join(parts[:i]), ModuleType(".".join(parts[:i])))
        vars(sys.modules[name]).update(content)
    spec = importlib.util.spec_from_file_location("steer_evaluator", STEER / "maniskill2_evaluator_steer.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    # The keys that MolmoActInferenceTEST.step returns
    raw_action = dict(world_vector=np.zeros(3), rotation_delta=np.zeros(3), open_gripper=np.ones(1))
    action = dict(world_vector=np.zeros(3), rot_axangle=np.zeros(3), gripper=np.ones(1), terminate_episode=np.zeros(1))
    plot = policy_method("visualize_epoch")
    model = SimpleNamespace(
        reset=lambda task: None,
        step=lambda *a: (raw_action, action, image.copy()),
        visualize_epoch=lambda *a, **k: plot(None, *a, **k))
    monkeypatch.chdir(tmp_path)

    assert evaluator.run_maniskill2_eval_single_episode(
        model, "checkpoint", "widowx", "env", "scene", 0.1, 0.0, [0, 0, 0, 1], "mode", obj_episode_id=0, logging_dir="results")
    assert len(list(tmp_path.glob("results/**/actions/*.png"))) == 1
