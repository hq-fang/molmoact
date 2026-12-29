"""The Hugging Face model file has to stand alone, so it repeats the parser of the vLLM file. Keep both equal."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["olmo", "experiments/libero", "SteerSimplerEnv", "scripts", "launch_scripts", "preprocess"]
HELPERS = {
    "NUM_RE", "DEPTH_RE", "OUTER_BLOCK_RE", "_is_number", "_has_non_ascii", "_to_number",
    "extract_depth_string", "extract_trace_lists", "extract_action_token_lists",
}
METHODS = {"_check_unnorm_key", "get_action_dim", "get_action_stats", "parse_action", "parse_trace", "parse_depth"}


def parser_code(path, class_name):
    code = {}
    for node in ast.parse((ROOT / path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in HELPERS:
            code[node.targets[0].id] = ast.unparse(node)
        elif isinstance(node, ast.FunctionDef) and node.name in HELPERS:
            code[node.name] = ast.unparse(node)
        elif isinstance(node, ast.ClassDef) and node.name == class_name:
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name in METHODS:
                    method.decorator_list = []  # the model wraps them in torch.no_grad
                    code[method.name] = ast.unparse(method)
    return code


def test_both_parsers_are_equal():
    hf = parser_code("olmo/hf_model/molmoact/modeling_molmoact.py", "MolmoActForActionReasoning")
    vllm = parser_code("olmo/vllm/molmoact/molmoact.py", "MolmoActParser")
    assert set(hf) == set(vllm) == HELPERS | METHODS
    for name in hf:
        assert hf[name] == vllm[name], name


def test_there_is_no_third_copy():
    # only the source folders: a build folder or a virtual environment may hold copies
    sources = [p for folder in SOURCES for p in (ROOT / folder).rglob("*.py")]
    copies = [p for p in sources if "def parse_action(self" in p.read_text(encoding="utf-8")]
    assert sorted(str(p.relative_to(ROOT)) for p in copies) == [
        "olmo/hf_model/molmoact/modeling_molmoact.py",
        "olmo/vllm/molmoact/molmoact.py",
    ]
