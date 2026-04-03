from __future__ import annotations


class Gate:
    def __init__(self, auto_accept: bool = True) -> None:
        self.auto_accept = auto_accept

    def emit_request(self, phase: str, summary: str) -> tuple[bool, str]:
        if self.auto_accept:
            return True, ""

        print(f"\n{'='*60}")
        print(f"[Gate] Phase: {phase}")
        print(f"[Gate] Summary:\n{summary}")
        print(f"{'='*60}")
        print("Type 'accept' to proceed, or 'reject: <your feedback>' to retry.")
        response = input("> ").strip()

        if response.lower().startswith("reject:"):
            feedback = response[len("reject:"):].strip()
            return False, feedback
        return True, ""
