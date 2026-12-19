"""Architectural, encapsulation, and file-layout contract tests across ``systems/``, ``planning/``, ``learning/``, and ``scripts/``."""

from __future__ import annotations

import ast
import os
import re
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from planning.config import validate_system_config
from systems.franka.franka_model import Q_READY
from systems.franka.franka_system import FrankaSystem

CORE_PACKAGES = ("systems", "planning", "learning")
ALL_SOURCE_DIRS = ("systems", "planning", "learning", "scripts")
MAX_SOURCE_FILE_LINES = 500
ALLOWED_PRIVATE_ATTR_EXPRESSIONS = {
    ("systems/franka/franka_model.py", "substitution_args._eval_find"),
}


def _camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _iter_python_files(root: Path, dirs: tuple[str, ...], *, skip_init: bool = False) -> list[Path]:
    files: list[Path] = []
    for folder in dirs:
        for path in sorted((root / folder).rglob("*.py")):
            if skip_init and path.name == "__init__.py":
                continue
            files.append(path)
    return files


class ArchitectureContractsTests(unittest.TestCase):
    """Enforce one owner per file named after it, encapsulation boundaries, and layering."""

    root = Path(PROJECT_ROOT)

    def test_every_file_has_one_owner_named_after_it(self) -> None:
        """A file's owner is the class named after it, or (in a function module) its public functions; its other
        classes are the owner's records, settings and helpers. No class is private or defined twice."""
        violations: list[str] = []
        defined: dict[str, str] = {}
        for path in _iter_python_files(self.root, CORE_PACKAGES, skip_init=True):
            tree = ast.parse(path.read_text(), filename=str(path))
            classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
            functions = [node.name for node in tree.body if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")]
            rel = path.relative_to(self.root).as_posix()
            for cname in classes:
                if cname.startswith("_"):
                    violations.append(f"{rel}: defines private top-level class '{cname}'")
                if cname in defined:
                    violations.append(f"{rel}: class '{cname}' is also defined in {defined[cname]}")
                defined[cname] = rel
            if classes and not functions and path.stem not in {_camel_to_snake(cname) for cname in classes}:
                violations.append(f"{rel}: none of its classes {classes} is named after the file")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_no_cross_object_private_attribute_access(self) -> None:
        violations: list[str] = []
        for path in _iter_python_files(self.root, ALL_SOURCE_DIRS):
            rel = path.relative_to(self.root).as_posix()
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Attribute):
                    continue
                if not node.attr.startswith("_") or node.attr.startswith("__"):
                    continue
                if isinstance(node.value, ast.Name) and node.value.id in ("self", "cls", "super"):
                    continue
                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "super":
                    continue
                expr = ast.unparse(node)
                if (rel, expr) in ALLOWED_PRIVATE_ATTR_EXPRESSIONS:
                    continue
                violations.append(f"{rel}:{node.lineno}: {expr}")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_no_cross_module_private_symbol_imports(self) -> None:
        violations: list[str] = []
        for path in _iter_python_files(self.root, ALL_SOURCE_DIRS):
            rel = path.relative_to(self.root).as_posix()
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name.startswith("_") and not alias.name.startswith("__"):
                            violations.append(f"{rel}:{node.lineno}: imports private symbol '{alias.name}'")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_no_private_symbols_in_public_annotations_or_all(self) -> None:
        violations: list[str] = []
        for path in _iter_python_files(self.root, CORE_PACKAGES, skip_init=True):
            rel = path.relative_to(self.root).as_posix()
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                            anns = ([item.returns] if item.returns else []) + [
                                arg.annotation for arg in item.args.args + item.args.kwonlyargs if arg.annotation
                            ]
                            for ann in anns:
                                for sub in ast.walk(ann):
                                    if (
                                        isinstance(sub, ast.Name)
                                        and sub.id.startswith("_")
                                        and not sub.id.startswith("__")
                                    ) or (
                                        isinstance(sub, ast.Attribute)
                                        and sub.attr.startswith("_")
                                        and not sub.attr.startswith("__")
                                    ):
                                        violations.append(
                                            f"{rel}:{item.lineno} {node.name}.{item.name}: {ast.unparse(ann)}"
                                        )
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if (
                            isinstance(target, ast.Name)
                            and target.id == "__all__"
                            and isinstance(node.value, (ast.List, ast.Tuple))
                        ):
                            for elt in node.value.elts:
                                if (
                                    isinstance(elt, ast.Constant)
                                    and isinstance(elt.value, str)
                                    and elt.value.startswith("_")
                                ):
                                    violations.append(f"{rel}:{node.lineno}: __all__ exports '{elt.value}'")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_layering_systems_and_config_loaders(self) -> None:
        forbidden_systems_roots = {"torch", "planning", "learning"}
        for path in _iter_python_files(self.root, ("systems",)):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    roots = {node.module.split(".")[0]}
                else:
                    continue
                self.assertTrue(
                    roots.isdisjoint(forbidden_systems_roots),
                    f"{path.name} imports forbidden module(s): {sorted(roots & forbidden_systems_roots)}",
                )

        loaders_path = self.root / "learning" / "config_loaders.py"
        tree = ast.parse(loaders_path.read_text(), filename=str(loaders_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                self.assertNotIn("policy_factory", node.module)
            elif isinstance(node, ast.Import):
                self.assertFalse(any("policy_factory" in alias.name for alias in node.names))

    def test_no_source_file_exceeds_500_lines(self) -> None:
        violations: list[str] = []
        for path in _iter_python_files(self.root, ALL_SOURCE_DIRS):
            line_count = len(path.read_text().splitlines())
            if line_count > MAX_SOURCE_FILE_LINES:
                violations.append(f"{path.relative_to(self.root).as_posix()}: {line_count} lines (> {MAX_SOURCE_FILE_LINES})")
        self.assertEqual(violations, [], "\n".join(violations))


class FrankaCollisionContactContractTests(unittest.TestCase):
    def test_last_collision_contact_reports_unknown_before_collision_and_contact_after(self) -> None:
        base_sim = FrankaSystem(validate_system_config({}))
        state = np.concatenate([Q_READY, np.zeros(2 * base_sim.n)])
        self.assertEqual(base_sim.last_collision_contact(), ("?", -1))
        self.assertFalse(base_sim.collides(state))
        self.assertEqual(base_sim.last_collision_contact(), ("?", -1))

        tcp = base_sim.tcp_position(Q_READY).tolist()
        obs_sim = FrankaSystem(validate_system_config({"obstacles": [{"position": tcp, "radius": 0.15}]}))
        self.assertEqual(obs_sim.last_collision_contact(), ("?", -1))
        self.assertTrue(obs_sim.collides(state))
        link_name, obstacle_index = obs_sim.last_collision_contact()
        self.assertIsInstance(link_name, str)
        self.assertNotEqual(link_name, "?")
        self.assertEqual(obstacle_index, 0)


if __name__ == "__main__":
    unittest.main()
