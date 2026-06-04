"""Compatibility engine — validates pose/background combos per category and fabric."""

import json
from pathlib import Path
from typing import List, Dict, Any
from utils.logger import logger

_SAFE_POSES = ["standing_front", "standing_side", "hands_joined"]
_SAFE_BACKGROUNDS = ["studio_white", "minimal_grey"]

_RULES_PATH = Path(__file__).parent.parent / "compatibility" / "rules.json"


class CompatibilityEngine:
    """Loads garment compatibility rules and validates combinations."""

    def __init__(self) -> None:
        """Initialise and load rules from JSON."""
        self._rules: Dict[str, Any] = {}
        self._load_rules()

    def _load_rules(self) -> None:
        """Load rules.json into memory."""
        try:
            with open(_RULES_PATH, "r", encoding="utf-8") as f:
                self._rules = json.load(f)
            logger.info(f"Compatibility rules loaded: {list(self._rules.keys())}")
        except Exception as e:
            logger.error(f"Failed to load compatibility rules: {e}")
            self._rules = {}

    def get_allowed_poses(self, category: str, fabric: str) -> List[str]:
        """Return allowed poses for a category+fabric combination."""
        try:
            return self._rules[category][fabric]["allowed_poses"]
        except KeyError:
            logger.warning(f"No pose rules for {category}/{fabric} — using safe defaults")
            return _SAFE_POSES

    def get_allowed_backgrounds(self, category: str, fabric: str) -> List[str]:
        """Return allowed backgrounds for a category+fabric combination."""
        try:
            return self._rules[category][fabric]["allowed_backgrounds"]
        except KeyError:
            logger.warning(f"No background rules for {category}/{fabric} — using safe defaults")
            return _SAFE_BACKGROUNDS

    def is_valid_combination(self, category: str, fabric: str, pose: str, background: str) -> bool:
        """Return True if pose and background are both allowed for this category+fabric."""
        try:
            allowed_poses = self.get_allowed_poses(category, fabric)
            allowed_backgrounds = self.get_allowed_backgrounds(category, fabric)
            blocked = self._rules.get(category, {}).get(fabric, {}).get("blocked_poses", [])

            if pose in blocked:
                logger.warning(f"Pose '{pose}' is blocked for {category}/{fabric}")
                return False
            if pose not in allowed_poses:
                logger.warning(f"Pose '{pose}' not in allowed list for {category}/{fabric}")
                return False
            if background not in allowed_backgrounds:
                logger.warning(f"Background '{background}' not allowed for {category}/{fabric}")
                return False
            return True
        except Exception as e:
            logger.error(f"Compatibility check error: {e}")
            return False


compatibility_engine = CompatibilityEngine()
