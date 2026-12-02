"""Parsing and tree-walking behavior for the graph query language."""

import pytest

from project.graph_query_parser import nodes_count, program_to_tree, tree_to_program


def test_empty_program_has_rule_and_eof_nodes():
    tree, valid = program_to_tree("")
    assert valid
    assert nodes_count(tree) == 2
    assert tree_to_program(tree) == ""


def test_nested_queries_and_regular_expressions_round_trip():
    program = """
        let g is graph
        add edge (1, "a", 2) to g
        let q = "a"^[1..3] . q | "b"
        let r = for v in [1,2] for u in [2]
            return u,v where u reachable from v in g by (q & "a")
        remove vertices return v where u reachable from v in g by q from g
    """
    tree, valid = program_to_tree(program)
    assert valid

    restored = tree_to_program(tree)
    other_tree, other_valid = program_to_tree(restored)
    assert other_valid
    assert nodes_count(tree) == nodes_count(other_tree)


@pytest.mark.parametrize(
    "program",
    [
        'let x "a"',
        "let x = [1,]",
        "let X = 1",
        "let x = 01",
        'let x = "ab"',
        "add edge (1,2) to g",
        "let x = [1] @",
    ],
)
def test_invalid_programs_are_reported(program):
    tree, valid = program_to_tree(program)
    assert tree is not None
    assert not valid


def test_generator_eof_marker_is_not_a_language_token():
    tree, valid = program_to_tree("let x = 1 <EOF>\n")
    assert valid
    assert tree_to_program(tree) == "let x = 1"
