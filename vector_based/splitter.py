import re

# I. INTRODUCTION
IEEE_ROMAN_RE = re.compile(
    r"^(?P<roman>[IVXLCDM]+)\.\s+(?P<title>.+?)\s*$",
    re.IGNORECASE
)

# A. Problem Formulation
IEEE_LETTER_RE = re.compile(
    r"^(?P<letter>[A-Z])\.\s+(?P<title>.+?)\s*$"
)

# 1) Data collection   (common in IEEE)
IEEE_NUMPAREN_RE = re.compile(
    r"^(?P<num>\d+)\)\s+(?P<title>.+?)\s*$"
)

# 1. Something (less common but seen)
IEEE_NUMDOT_RE = re.compile(
    r"^(?P<num>\d+)\.\s+(?P<title>.+?)\s*$"
)

def split_ieee_structure(text: str):
    lines = text.splitlines()

    blocks = []
    current = {
        "section_roman": "root",
        "section_title": "root",
        "sub_letter": None,
        "sub_title": None,
        "subsub_num": None,
        "subsub_title": None,
        "content_lines": []
    }

    def current_path():
        parts = []
        if current["section_roman"] != "root":
            parts.append(current["section_roman"].upper())
        if current["sub_letter"]:
            parts.append(current["sub_letter"])
        if current["subsub_num"]:
            parts.append(str(current["subsub_num"]))
        return ".".join(parts) if parts else "root"

    def flush():
        content = "\n".join(current["content_lines"]).strip()
        if content:  # only keep non-empty blocks
            blocks.append({
                "path": current_path(),
                "section_roman": current["section_roman"].upper() if current["section_roman"] else None,
                "section_title": current["section_title"],
                "subsection_letter": current["sub_letter"],
                "subsection_title": current["sub_title"],
                "subsub_num": current["subsub_num"],
                "subsub_title": current["subsub_title"],
                "content": content
            })
        current["content_lines"] = []

    for line in lines:
        s = line.strip()
        if not s:
            current["content_lines"].append(line)
            continue

        m_sec = IEEE_ROMAN_RE.match(s)
        if m_sec:
            flush()
            current.update({
                "section_roman": m_sec.group("roman"),
                "section_title": m_sec.group("title").strip(),
                "subsection_letter": None,
                "subsection_title": None,
                "subsub_num": None,
                "subsub_title": None,
            })
            continue

        m_sub = IEEE_LETTER_RE.match(s)
        if m_sub:
            flush()
            current.update({
                "subsection_letter": m_sub.group("letter"),
                "subsection_title": m_sub.group("title").strip(),
                "subsub_num": None,
                "subsub_title": None,
            })
            continue

        m_subsub = IEEE_NUMPAREN_RE.match(s) or IEEE_NUMDOT_RE.match(s)
        if m_subsub:
            flush()
            current.update({
                "subsub_num": int(m_subsub.group("num")),
                "subsub_title": m_subsub.group("title").strip(),
            })
            continue

        current["content_lines"].append(line)

    flush()
    return blocks


def main():
#     sample_text = """
# I. Introduction
# This is the introduction section.
# A. Problem Formulation
# This is the problem formulation subsection.
# 1) Data collection
# This is the data collection subsubsection.
# 1. Data collection alternative format
# This is the alternative format subsubsection.
# B. Another Subsection
# This is another subsection.
# II. Another Section
# This is another section.
# """
    file_path = "utils/document.txt"

    with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()

    blocks = split_ieee_structure(text)
    for block in blocks:
        print(f"Path: {block['path']}")
        print(f"Section: {block['section_roman']} - {block['section_title']}")
        if block['subsection_letter']:
            print(f"Subsection: {block['subsection_letter']} - {block['subsection_title']}")
        if block['subsubsection_num']:
            print(f"Subsubsection: {block['subsubsection_num']} - {block['subsubsection_title']}")
        print(f"Content:\n{block['content']}\n{'-'*40}")

if __name__ == "__main__":
    main()