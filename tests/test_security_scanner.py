"""Tests for security_scanner AST-based dangerous-operation blocking."""
from __future__ import annotations

from reanalysis_tool.security_scanner import scan


class TestSecurityScanner:
    def test_clean_code_passes(self):
        code = """
import pandas as pd
import numpy as np
import statsmodels.api as sm

df = pd.read_csv("data.csv")
X = sm.add_constant(df["x"])
model = sm.OLS(df["y"], X).fit()
print(json.dumps({"estimate": 1.0}))
"""
        issues = scan(code)
        assert issues == []

    def test_blocks_exec(self):
        code = 'exec("print(1)")'
        issues = scan(code)
        assert any("exec" in i for i in issues)

    def test_blocks_eval(self):
        code = 'eval("1+1")'
        issues = scan(code)
        assert any("eval" in i for i in issues)

    def test_blocks_subprocess(self):
        code = "import subprocess\nsubprocess.run(['ls'])"
        issues = scan(code)
        assert any("subprocess" in i for i in issues)

    def test_blocks_os_system(self):
        code = "import os\nos.system('rm -rf /')"
        issues = scan(code)
        assert any("os.system" in i for i in issues)

    def test_blocks_socket(self):
        code = "import socket\ns = socket.socket()"
        issues = scan(code)
        assert any("socket" in i for i in issues)

    def test_blocks_open(self):
        code = 'open("/etc/passwd").read()'
        issues = scan(code)
        assert any("open" in i for i in issues)

    def test_allows_pandas(self):
        code = "import pandas as pd\nimport numpy as np"
        issues = scan(code)
        assert issues == []

    def test_allows_statsmodels(self):
        code = "import statsmodels.api as sm"
        issues = scan(code)
        assert issues == []

    def test_blocks_urllib(self):
        code = "import urllib.request\nurllib.request.urlopen('http://evil.com')"
        issues = scan(code)
        assert any("urllib" in i for i in issues)

    def test_blocks_compile(self):
        code = "compile('x=1', '<string>', 'exec')"
        issues = scan(code)
        assert any("compile" in i for i in issues)

    def test_blocks_import_os(self):
        code = "from os import system\nsystem('ls')"
        issues = scan(code)
        assert any("os" in i for i in issues)

    def test_invalid_syntax_returns_error(self):
        code = "def foo(:\n    pass"
        issues = scan(code)
        assert "syntax errors" in issues[0].lower()
