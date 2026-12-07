# SPDX-License-Identifier: GPL-3.0-or-later
import subprocess
import tempfile
import unittest
from pathlib import Path
from documentation_only import documentation_only


class DocumentationPolicy(unittest.TestCase):
    def test_exact_tree_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def git(*args):
                return subprocess.check_output(["git","-C",temp,*args],
                                               stderr=subprocess.DEVNULL).decode().strip()
            git("init")
            git("config","user.name","Fixture")
            git("config","user.email","fixture@example.invalid")
            (root/"CHANGELOG.md").write_text("old")
            git("add",".")
            git("commit","-m","base")
            base = git("rev-parse","HEAD")
            (root/"CHANGELOG.md").write_text("new")
            git("commit","-am","docs")
            self.assertTrue(documentation_only(root,base,"HEAD"))
            self.assertFalse(documentation_only(root,"missing","HEAD"))
            self.assertFalse(documentation_only(root,base,base))
            for name in ("source.py","docs/script.py","docs/data.csv",".github/workflows/example.md"):
                path = root/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text("not documentation")
                git("add",".")
                git("commit","-m","mixed")
                self.assertFalse(documentation_only(root,base,"HEAD"))
                git("reset","--hard","HEAD~1")
            (root/"CHANGELOG.md").chmod(0o755)
            git("add",".")
            git("commit","-m","executable")
            self.assertFalse(documentation_only(root,base,"HEAD"))


if __name__ == "__main__":
    unittest.main()
