import prompts

def test_prompts_present():
    for name in ["SUPERVISOR_PROMPT", "MEMORY_PROMPT", "CODE_PROMPT", "DECISION_PROMPT", "IO_PROMPT"]:
        value = getattr(prompts, name)
        assert isinstance(value, str) and len(value) > 20
