"""Parse graph query programs and inspect their ANTLR parse trees."""

from antlr4 import CommonTokenStream, InputStream, ParseTreeWalker
from antlr4.error.ErrorListener import ErrorListener
from antlr4.ParserRuleContext import ParserRuleContext
from antlr4.tree.Tree import ParseTreeListener

from project.generated.GraphQueryLexer import GraphQueryLexer
from project.generated.GraphQueryParser import GraphQueryParser


class _SyntaxErrors(ErrorListener):
    def __init__(self) -> None:
        self.found = False

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        self.found = True


class _NodeCounter(ParseTreeListener):
    def __init__(self) -> None:
        self.count = 0

    def enterEveryRule(self, ctx):
        self.count += 1

    def visitTerminal(self, node):
        self.count += 1

    def visitErrorNode(self, node):
        self.count += 1


class _ProgramWriter(ParseTreeListener):
    def __init__(self) -> None:
        self.tokens: list[str] = []

    def visitTerminal(self, node):
        if node.symbol.type != -1:  # EOF is part of the tree, not the program.
            self.tokens.append(node.getText())


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    """Return the parse tree and report lexical or syntactic errors."""

    # Grammarinator's serializer writes its artificial EOF as literal text.
    if program.rstrip().endswith("<EOF>"):
        program = program.rstrip()[: -len("<EOF>")]

    errors = _SyntaxErrors()
    lexer = GraphQueryLexer(InputStream(program))
    lexer.removeErrorListeners()
    lexer.addErrorListener(errors)
    parser = GraphQueryParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(errors)
    tree = parser.prog()
    return tree, not errors.found


def nodes_count(tree: ParserRuleContext) -> int:
    """Count rule, terminal, and error nodes using the ANTLR walker."""

    listener = _NodeCounter()
    ParseTreeWalker.DEFAULT.walk(listener, tree)
    return listener.count


def tree_to_program(tree: ParserRuleContext) -> str:
    """Rebuild a program from terminal nodes in parse order."""

    listener = _ProgramWriter()
    ParseTreeWalker.DEFAULT.walk(listener, tree)
    return " ".join(listener.tokens)
