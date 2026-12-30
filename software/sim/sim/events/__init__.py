"""Physics-derived event detection for foosball simulation."""

from sim.events.detector import EventDetector, SimEvents
from sim.events.skills import SkillEventTracker, SkillEvents, TASK_MODES

__all__ = ["EventDetector", "SimEvents", "SkillEventTracker", "SkillEvents", "TASK_MODES"]
