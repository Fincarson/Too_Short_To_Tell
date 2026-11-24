"""Detector registry.

Add your detector here when it works. Keep the import inside the function so
that a missing heavy dependency (torch, transformers) does not break the other
five people's code.
"""


def get(name: str):
    if name == "stylometric":
        from .stylometric import StylometricDetector
        return StylometricDetector()
    if name == "fast_detectgpt":
        from .fast_detectgpt import FastDetectGPT
        return FastDetectGPT()
    if name == "gltr":
        from .gltr import GLTR
        return GLTR()
    if name == "log_rank":
        from .log_rank import LogRank
        return LogRank()
    if name == "roberta_ft":
        from .roberta_ft import RobertaFT
        return RobertaFT()
    raise KeyError(f"unknown detector: {name}")


AVAILABLE = ["stylometric", "fast_detectgpt", "gltr", "log_rank", "roberta_ft"]
