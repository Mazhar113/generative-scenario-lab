# Toy LLM adapter: simple template-based narrative
import json

def generate_report(title: str, metadata: dict) -> str:
    cond = metadata.get('cond', {})
    days = cond.get('days', 'N')
    scenario = cond.get('scenario', 'unknown')
    text = f"# {title}\n\n"
    text += f"**Scenario:** {scenario} (duration: {days} days)\n\n"
    text += "## Executive Summary\n"
    text += f"This brief describes a {days}-day {scenario} event. Key impacts: water availability reduced, agriculture affected, and critical infrastructures stressed.\n\n"
    text += "## Timeline & Impacts\n"
    text += "- Day 0: onset\n- Mid: shortages increase\n- End: emergency response triggered\n\n"
    text += "## Recommendations\n"
    text += "1. Activate water rationing.\n2. Prioritize hospital supply lines.\n3. Predeploy mobile water units.\n"
    return text
