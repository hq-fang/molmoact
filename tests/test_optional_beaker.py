import subprocess
import sys


def test_training_does_not_import_beaker():
    # `None` in `sys.modules` makes `import beaker` raise an ImportError
    code = "import sys; sys.modules['beaker'] = None; import scripts.train"
    subprocess.run([sys.executable, "-c", code], check=True)
