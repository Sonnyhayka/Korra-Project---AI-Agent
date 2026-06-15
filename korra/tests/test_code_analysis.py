from tools import code_analysis as ca

def test_python_valid():
    out = ca.analyze_python_code.invoke({"code": "def f(x):\n    return x + 1\n"})
    assert "Syntax: valid" in out
    assert "Functions: 1" in out

def test_python_syntax_error():
    out = ca.analyze_python_code.invoke({"code": "def f(:\n"})
    assert "Syntax error" in out

def test_c_leak_warning():
    out = ca.analyze_c_code.invoke({"code": "int *p = malloc(8);\n"})
    assert "leak" in out.lower()

def test_c_balanced():
    out = ca.analyze_c_code.invoke({"code": "int *p = malloc(8);\nfree(p);\n"})
    assert "balanced" in out.lower()

def test_riscv_classifies_r_type():
    out = ca.analyze_riscv_code.invoke({"code": "add x1, x2, x3\n"})
    assert "R-type: 1" in out
    assert "Instructions: 1" in out

def test_riscv_inline_label():
    out = ca.analyze_riscv_code.invoke({"code": "main: add x1, x2, x3\n"})
    assert "R-type: 1" in out
    assert "Instructions: 1" in out

def test_riscv_skips_directive():
    out = ca.analyze_riscv_code.invoke({"code": ".word 5\naddi x1, x0, 7\n"})
    assert "Instructions: 1" in out
    assert "I-type: 1" in out
