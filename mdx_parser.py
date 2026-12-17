"""Conservative offline MD/MDX parser for IssuePilot's LangChain documentation.

Features:
* Resolve local ``import Component from '/snippets/...mdx'`` and inline ``<Component />``.
* Preserve exact fenced code and all non-fenced code inside language directives.
* Separate ``:::python`` and ``:::js`` branches into distinct language sections.
* Keep common explanation text in both branches of a section.
* Avoid swallowing Python/JS import statements inside examples.

Does NOT execute JS/MDX, render arbitrary custom React components, or fetch remote snippets.
The source repository remains authoritative; failures to expand local references are logged.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

IMPORT_RE = re.compile(
    r'^\s*import\s+([A-Za-z_$][\w$]*)\s+from\s+[\'\"](/snippets/[^\'\"]+\.mdx)[\'\"]\s*;?\s*$'
)
ALL_IMPORT_RE = re.compile(r'^\s*import\s+.*?\s+from\s+[\'\"][^\'\"]+[\'\"]\s*;?\s*$')
COMPONENT_RE = re.compile(r'^\s*<([A-Za-z_$][\w$]*)(?:\s+[^<>]*?)?\s*/>\s*$')
PAIR_COMPONENT_RE = re.compile(r'^\s*<([A-Za-z_$][\w$]*)\s*>\s*</\1\s*>\s*$')
DIRECTIVE_OPEN_RE = re.compile(r'^\s*:::([\w-]+)(?:\s+.*)?$')
DIRECTIVE_CLOSE_RE = re.compile(r'^\s*:::\s*$')
FENCE_RE = re.compile(r'^\s*(`{3,}|~{3,})([^\n]*)$')
HEADER_RE = re.compile(r'^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$')
HTML_COMMENT_START = re.compile(r'^\s*<!--')
MDX_COMMENT_START = re.compile(r'^\s*\{/\*')
ONLY_UI_TAG = re.compile(r'^\s*</?[A-Z][\w.:-]*(?:\s[^<>]*?)?\s*/?>\s*$')
UI_TAG = re.compile(r'</?[A-Z][\w.:-]*(?:\s[^<>]*?)?\s*/?>')
LANGUAGE_DIRECTIVES = {"python": "python", "py": "python", "js": "javascript", "javascript": "javascript", "typescript": "javascript", "ts": "javascript"}
FENCE_LANGUAGES = {
    "python": "python", "py": "python", "ipython": "python",
    "javascript": "javascript", "js": "javascript", "jsx": "javascript",
    "ts": "javascript", "typescript": "javascript", "tsx": "javascript",
}


@dataclass
class ParsedSection:
    heading: str
    language: str  # "python", "javascript", or "any"
    text: str
    snippets: list[str] = field(default_factory=list)


@dataclass
class ParseStats:
    inlined_snippets: set[str] = field(default_factory=set)
    unresolved_snippets: set[str] = field(default_factory=set)
    ignored_dynamic_components: set[str] = field(default_factory=set)


@dataclass
class TaggedLine:
    text: str
    language: str | None
    snippet: str | None = None
    is_header: bool = False


def normalized(raw: str) -> str:
    return raw.replace('\r\n', '\n').replace('\r', '\n').lstrip('\ufeff')


def drop_frontmatter(raw: str) -> str:
    return re.sub(r'\A---[ \t]*\n.*?\n---[ \t]*(?:\n|\Z)', '', normalized(raw), count=1, flags=re.S)


def inferred_language(source: str) -> str | None:
    s = source.lower().replace('\\', '/')
    if '/python/' in s or re.search(r'-py\.mdx?$', s):
        return 'python'
    if '/javascript/' in s or re.search(r'-(?:js|ts)\.mdx?$', s):
        return 'javascript'
    return None


def clean_non_code(line: str) -> str:
    """Remove only obviously presentational JSX; preserve text and inline code."""
    if ONLY_UI_TAG.fullmatch(line):
        return ''
    # Preserve textual content surrounded by a JSX layout wrapper.
    return UI_TAG.sub('', line)


class MdxParser:
    def __init__(self, repo: str | Path, max_depth: int = 6):
        self.repo = Path(repo).resolve()
        self.src = (self.repo / 'src').resolve()
        self.max_depth = max_depth
        self.stats = ParseStats()

    def _load_mdx(self, rel_path: str, stack: tuple[str, ...] = ()) -> str:
        """Read local MDX; inline imported snippets via explicit component references."""
        if rel_path in stack:
            self.stats.unresolved_snippets.add('cycle: ' + ' -> '.join((*stack, rel_path)))
            return ''
        if len(stack) >= self.max_depth:
            self.stats.unresolved_snippets.add('depth limit: ' + rel_path)
            return ''
        path = (self.repo / rel_path).resolve()
        if not path.is_relative_to(self.src) or not path.is_file():
            self.stats.unresolved_snippets.add(rel_path)
            return ''
        raw = drop_frontmatter(path.read_text(encoding='utf-8-sig', errors='replace'))
        imports: dict[str, str] = {}
        imported: list[str] = []
        in_fence: tuple[str, int] | None = None
        for line in raw.splitlines():
            f = FENCE_RE.match(line)
            if f:
                sym = f.group(1)
                if in_fence is None:
                    in_fence = (sym[0], len(sym))
                elif sym[0] == in_fence[0] and len(sym) >= in_fence[1] and not f.group(2).strip():
                    in_fence = None
                imported.append(line)
                continue
            if in_fence:
                imported.append(line)
                continue
            m = IMPORT_RE.match(line)
            if m:
                imports[m.group(1)] = 'src' + m.group(2)
                continue
            # Drop MDX component imports but do not drop code imports from Python/TS snippets.
            # Those snippets are commonly fenced; the only removed lines here are actual
            # import declarations with a 'from' string in MDX context.
            if ALL_IMPORT_RE.match(line) and ('/snippets/' in line or '.jsx' in line or '.tsx' in line):
                continue
            imported.append(line)
        expanded = []
        in_fence = None
        for line in imported:
            f = FENCE_RE.match(line)
            if f:
                sym = f.group(1)
                if in_fence is None:
                    in_fence = (sym[0], len(sym))
                elif sym[0] == in_fence[0] and len(sym) >= in_fence[1] and not f.group(2).strip():
                    in_fence = None
                expanded.append(line)
                continue
            if not in_fence:
                component = COMPONENT_RE.match(line) or PAIR_COMPONENT_RE.match(line)
                if component and component.group(1) in imports:
                    dependency = imports[component.group(1)]
                    embedded = self._load_mdx(dependency, (*stack, rel_path))
                    if embedded.strip():
                        self.stats.inlined_snippets.add(dependency)
                        # Keep an inspectable provenance comment; it won't be part of the
                        # embedding because the tagged-line parser removes comments.
                        expanded.extend([f'<!-- Source snippet: {dependency} -->', embedded,
                                         '<!-- End source snippet -->'])
                    else:
                        expanded.append(f'[Code snippet unavailable: {dependency}]')
                    continue
            expanded.append(line)
        return '\n'.join(expanded)

    def _tag_lines(self, body: str) -> list[TaggedLine]:
        out: list[TaggedLine] = []
        directives: list[str | None] = []
        in_fence: tuple[str, int, str | None] | None = None
        in_comment: str | None = None
        for line in body.splitlines():
            stripped = line.strip()
            if in_comment:
                if in_comment in line:
                    in_comment = None
                continue
            if HTML_COMMENT_START.match(line):
                if '-->' not in line:
                    in_comment = '-->'
                continue
            if MDX_COMMENT_START.match(line):
                if '*/}' not in line:
                    in_comment = '*/}'
                continue

            active_directive = next((x for x in reversed(directives) if x is not None), None)
            f = FENCE_RE.match(line)
            if f:
                seq = f.group(1)
                if in_fence is None:
                    language_name = f.group(2).strip().split(maxsplit=1)[0].lower() if f.group(2).strip() else ''
                    fence_language = FENCE_LANGUAGES.get(language_name)
                    in_fence = (seq[0], len(seq), fence_language)
                    code_language = active_directive or fence_language
                else:
                    code_language = active_directive or in_fence[2]
                    if seq[0] == in_fence[0] and len(seq) >= in_fence[1] and not f.group(2).strip():
                        in_fence = None
                out.append(TaggedLine(line, code_language))
                continue
            if in_fence:
                out.append(TaggedLine(line, active_directive or in_fence[2]))
                continue

            opening = DIRECTIVE_OPEN_RE.fullmatch(stripped)
            if opening:
                directives.append(LANGUAGE_DIRECTIVES.get(opening.group(1).lower()))
                continue
            if DIRECTIVE_CLOSE_RE.fullmatch(stripped):
                if directives:
                    directives.pop()
                continue
            # A leading markdown heading counts only outside code and directives;
            # heading-like text INSIDE a language tab is treated as ordinary text.
            h = HEADER_RE.match(line)
            is_header = bool(h and active_directive is None)
            cleaned = clean_non_code(line)
            if cleaned or not stripped:
                out.append(TaggedLine(cleaned, active_directive, is_header=is_header))
        return out

    def parse(self, rel_path: str) -> list[ParsedSection]:
        self.stats = ParseStats()
        source_lang = inferred_language(rel_path)
        tagged = self._tag_lines(self._load_mdx(rel_path))
        headings: dict[int, str] = {}
        sections: list[tuple[str, list[TaggedLine]]] = []
        current: list[TaggedLine] = []

        def flush() -> None:
            if any(x.text.strip() for x in current):
                sections.append((' > '.join(headings[k] for k in sorted(headings)), list(current)))
            current.clear()

        for entry in tagged:
            header = HEADER_RE.match(entry.text) if entry.is_header else None
            if header:
                flush()
                level = len(header.group(1))
                headings = {k: v for k, v in headings.items() if k < level}
                headings[level] = header.group(2).strip()
            else:
                current.append(entry)
        flush()

        result: list[ParsedSection] = []
        for heading, entries in sections:
            langs = {x.language for x in entries if x.language is not None}
            # Neutral sections are indexed once. Sections with language variants are
            # indexed per language; shared paragraphs appear in each variant.
            variants = sorted(langs) if langs else [source_lang or 'any']
            if source_lang and langs and source_lang in langs:
                variants = [source_lang]
            for variant in variants:
                selected = [x.text for x in entries if x.language is None or x.language == variant]
                text = re.sub(r'\n{4,}', '\n\n\n', '\n'.join(selected)).strip()
                # Drop empty language tabs that have no actual content.
                if not text or re.fullmatch(r'(?:\s|\[Code snippet unavailable:.*?\])*', text, flags=re.S):
                    continue
                result.append(ParsedSection(heading=heading, language=variant, text=text))
        return result


def main():
    ap = argparse.ArgumentParser(description='Inspect expanded MDX page, no embeddings or Qdrant required')
    ap.add_argument('--repo', default='langchain-docs')
    ap.add_argument('--file', default='src/oss/langchain/short-term-memory.mdx')
    ap.add_argument('--language', choices=['all', 'python', 'javascript', 'any'], default='all')
    ap.add_argument('--max-chars', type=int, default=2200)
    args = ap.parse_args()
    parser = MdxParser(args.repo)
    sections = parser.parse(args.file)
    print(f'{args.file}: {len(sections)} parsed sections')
    print(f'Expanded {len(parser.stats.inlined_snippets)} different snippets')
    for s in sorted(parser.stats.inlined_snippets):
        print('  +', s)
    for s in sorted(parser.stats.unresolved_snippets):
        print('  ! unresolved:', s)
    for section in sections:
        if args.language != 'all' and section.language != args.language:
            continue
        print('\n' + '=' * 72)
        print(f'Section: {section.heading or "(root)"} | language: {section.language}')
        print(section.text[:args.max_chars])


if __name__ == '__main__':
    main()
