import ast
import re
from langchain_core.tools import StructuredTool

def _analyze_python_code(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"Python analysis\nSyntax error at line {e.lineno}: {e.msg}"
    except (ValueError, RecursionError, MemoryError) as e:
        return f"Python analysis\nCould not parse code: {type(e).__name__}"
    nodes = list(ast.walk(tree))
    functions = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in nodes)
    classes = sum(isinstance(n, ast.ClassDef) for n in nodes)
    loops = sum(isinstance(n, (ast.For, ast.While)) for n in nodes)
    conditionals = sum(isinstance(n, ast.If) for n in nodes)
    imports = sum(isinstance(n, (ast.Import, ast.ImportFrom)) for n in nodes)
    out = "Python analysis\n"
    out += "Syntax: valid\n"
    out += f"Lines: {len(code.splitlines())}\n"
    out += f"Functions: {functions}\n"
    out += f"Classes: {classes}\n"
    out += f"Loops: {loops}\n"
    out += f"Conditionals: {conditionals}\n"
    out += f"Imports: {imports}"
    return out

def _analyze_c_code(code: str) -> str:
    allocations = len(re.findall(r"\b(malloc|calloc|realloc)\b", code))
    frees = len(re.findall(r"\bfree\b", code))
    pointers = len(re.findall(r"\*", code))
    includes = len(re.findall(r"#\s*include", code))
    out = "C analysis\n"
    out += f"Lines: {len(code.splitlines())}\n"
    out += f"Includes: {includes}\n"
    out += f"Allocations: {allocations}\n"
    out += f"Frees: {frees}\n"
    out += f"Pointer tokens: {pointers}\n"
    if allocations > frees:
        out += "Warning: more allocations than frees, possible memory leak"
    else:
        out += "Allocation and free counts look balanced"
    return out

def _analyze_riscv_code(code: str) -> str:
    r_type = {"add", "sub", "and", "or", "xor", "sll", "srl", "sra", "slt", "sltu"}
    i_type = {"addi", "andi", "ori", "xori", "slli", "srli", "srai", "slti", "sltiu", "lw", "lb", "lh", "lbu", "lhu", "jalr"}
    s_type = {"sw", "sb", "sh"}
    b_type = {"beq", "bne", "blt", "bge", "bltu", "bgeu"}
    counts = {"R": 0, "I": 0, "S": 0, "B": 0, "other": 0}
    instructions = 0
    for raw in code.splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        mnemonic = parts[0].lower()
        if mnemonic.endswith(":"):
            if len(parts) < 2:
                continue
            mnemonic = parts[1].lower()
        if mnemonic.startswith("."):
            continue
        instructions += 1
        if mnemonic in r_type:
            counts["R"] += 1
        elif mnemonic in i_type:
            counts["I"] += 1
        elif mnemonic in s_type:
            counts["S"] += 1
        elif mnemonic in b_type:
            counts["B"] += 1
        else:
            counts["other"] += 1
    out = "RISC-V analysis\n"
    out += f"Instructions: {instructions}\n"
    out += f"R-type: {counts['R']}\n"
    out += f"I-type: {counts['I']}\n"
    out += f"S-type: {counts['S']}\n"
    out += f"B-type: {counts['B']}\n"
    out += f"Other: {counts['other']}"
    return out

analyze_python_code = StructuredTool.from_function(func=_analyze_python_code, name="analyze_python_code", description="Statically analyze Python code for syntax and structure")
analyze_c_code = StructuredTool.from_function(func=_analyze_c_code, name="analyze_c_code", description="Statically analyze C code for memory allocation and pointers")
analyze_riscv_code = StructuredTool.from_function(func=_analyze_riscv_code, name="analyze_riscv_code", description="Classify RISC-V assembly instructions by type")

CODE_TOOLS = [analyze_python_code, analyze_c_code, analyze_riscv_code]
