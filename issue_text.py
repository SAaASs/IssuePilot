"""Extract reported symptoms and diagnostic traces from a Markdown issue body."""

import re


TRACE = re.compile(
    r"Traceback \(most recent call last\)|^\s*File \".+\", line \d+|"
    r"^\s*at (?:\S+\s+\(|\S+:\d+:\d+)|^\s*(?:Caused by:|panic:|goroutine \d+ \[)|"
    r"^\s*(?:[\w.]*Error|[\w.]*Exception):", re.M
)
SKIP = re.compile(
    r"^(?:environment|system (?:info|details|configuration)|versions?|dependencies|"
    r"additional (?:context|information)|related (?:issues|links)|checklist|"
    r"(?:proposed |possible )?(?:solution|fix)|workaround|configuration|"
    r"operating system|platform|os|(?:python|package|node|browser|library|langchain) version|"
    r"system information|screenshots?|before submitting|confirmation|prerequisites|"
    r"checked other resources|code of conduct|who can help|"
    r"окружение|верси[ия]|дополнительная информация|решение)(?:\b|$)", re.I
)
PLACEHOLDER = re.compile(
    r"^(?:[-*]\s*\[[ xX]\].*|_?no response_?|n/?a|none|"
    r"(?:a clear and concise description|please (?:provide|describe|paste|fill)|"
    r"if applicable, add screenshots|i confirm that i|"
    r"thanks for (?:opening|filing)).*)[.! ]*$", re.I
)


def extract_body(body):
    body = re.sub(r"<!--.*?(?:-->|\Z)", "", body or "", flags=re.S)
    body = re.sub(r"!\[[^\]\n]*\]\([^\n)]*\)|<img\b[^>]*>", "", body, flags=re.I)
    description, traces, block = [], [], []
    fence = None
    skipped_level = None
    trace_section = False

    def flush():
        value = "\n".join(block).strip("\n")
        if value.strip():
            if TRACE.search(value) or trace_section:
                traces.append(value)
            elif skipped_level is None:
                description.append(value)
        block.clear()

    for line in body.splitlines():
        stripped = line.strip()
        marker = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence:
            if stripped.startswith(fence) and not stripped[len(fence):].strip(fence[0]):
                flush()
                fence = None
            else:
                block.append(line)
            continue
        if marker:
            flush()
            fence = marker[1]
            continue
        heading = re.fullmatch(r"(#{1,6})\s+(.+?)\s*#*|\*\*(.+?)\*\*\s*:?", stripped)
        if heading:
            flush()
            level = len(heading[1] or "#")
            label = (heading[2] or heading[3]).strip(" :")
            if skipped_level is None or level <= skipped_level:
                skipped_level = level if SKIP.match(label) else None
            trace_section = bool(re.search(r"traceback|stack\s*trace|error (?:output|log)", label, re.I))
            continue
        # Older templates also use single-line fields such as "- OS: Linux".
        field, separator, _ = stripped.lstrip("-* ").partition(":")
        if separator and SKIP.fullmatch(field.strip(" *")):
            flush()
            continue
        if not stripped or PLACEHOLDER.fullmatch(stripped) or re.fullmatch(
                r"</?(?:details|summary)>.*|[-*_]{3,}", stripped, re.I):
            flush()
            continue
        if TRACE.match(line) and block and not TRACE.search("\n".join(block)):
            flush()
        block.append(line)
    flush()
    return "\n\n".join(description), "\n\n".join(traces)
