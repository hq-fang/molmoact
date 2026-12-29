import ast
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_changes_sh_installs_every_module_the_evaluator_imports(tmp_path):
    shutil.copytree(ROOT / "SteerSimplerEnv", tmp_path / "molmoact" / "SteerSimplerEnv")
    (tmp_path / "SimplerEnv" / "simpler_env").mkdir(parents=True)
    subprocess.run(["bash", "molmoact/SteerSimplerEnv/changes.sh"], cwd=tmp_path, check=True)

    evaluator = tmp_path / "SimplerEnv/simpler_env/evaluation/maniskill2_evaluator_steer.py"
    imported = {n.module for n in ast.walk(ast.parse(evaluator.read_text())) if isinstance(n, ast.ImportFrom)}
    shipped = {p.stem for p in (ROOT / "SteerSimplerEnv").glob("*.py")}
    needed = [m for m in imported if m.startswith("simpler_env.") and m.split(".")[-1] in shipped]
    assert "simpler_env.utils.traj_interface" in needed
    for module in needed:
        assert (tmp_path / "SimplerEnv" / (module.replace(".", "/") + ".py")).is_file(), module
