import ast
from pathlib import Path

import cv2
import numpy as np
import pytest

LIBERO = Path(__file__).resolve().parents[1] / "experiments" / "libero"


@pytest.mark.parametrize("script", ["run_libero_eval.py", "run_libero_eval_vllm.py"])
def test_parsed_trace_is_drawn(script):
    # the scripts import the simulator, so run only the statement that draws the trace
    tree = ast.parse((LIBERO / script).read_text())
    draw = [n for n in ast.walk(tree) if isinstance(n, ast.Try) and "cv2.line" in ast.unparse(n)]
    assert len(draw) == 1
    scope = {
        "np": np,
        "cv2": cv2,
        "visualize": np.zeros((256, 256, 3), np.uint8),
        "traj": [[[155, 107], [179, 63], [204, 5]]],  # what parse_trace returns: a list of traces
    }
    exec(ast.unparse(draw[0]), scope)
    assert scope["visualize_annotated"].any()

    scope["traj"] = None
    exec(ast.unparse(draw[0]), scope)
    assert not scope["visualize_annotated"].any()
