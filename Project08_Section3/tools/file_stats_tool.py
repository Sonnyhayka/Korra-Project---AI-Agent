#!/usr/bin/env python3
"""
File: file_stats_tool.py
Author: Sonny Haykasaryan
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 08 – Korra - Full Stack Containerization
Section: 3
Date Created: November 30, 2025
Version: 4.0
License: Educational Use
"""

import json
import subprocess
from pathlib import Path
from langchain_core.tools import tool

@tool
def analyze_file_statistics(filename: str) -> dict:
    """
    Analyze text file statistics by invoking the compiled C tool.
    
    Args:
        filename: Path to the text file to analyze
    
    Returns:
        dict: Dictionary containing file statistics or error information
    """
    try:
        tool_path = (Path(__file__).parent / "file_stats.exe").resolve()
        file_path = Path(filename).resolve()
        
        result = subprocess.run(
            [str(tool_path), str(file_path)],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        stdout_clean = result.stdout.strip()
        stderr_clean = result.stderr.strip()
        
        if result.returncode == 0 and stdout_clean:
            try:
                stdout_clean = stdout_clean.replace("\\", "\\\\")
                return json.loads(stdout_clean)
            except json.JSONDecodeError as e:
                return {
                    "error": "Invalid JSON output from tool",
                    "raw_output": stdout_clean,
                    "status": "error",
                    "decode_error": str(e)
                }
        else:
            return {"error": f"Tool failed: {stderr_clean}", "status": "error"}
    
    except subprocess.TimeoutExpired:
        return {"error": "Tool execution timed out", "status": "error"}
    except Exception as e:
        return {"error": f"Integration error: {str(e)}", "status": "error"}

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python file_stats_tool.py <filename>")
        sys.exit(1)
    
    result = analyze_file_statistics.invoke({"filename": sys.argv[1]})
    print("LangGraph Tool Result:")
    print(json.dumps(result, indent=2))
