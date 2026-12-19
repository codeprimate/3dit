"""A tiny terminal: replays what 3dit writes to stderr and returns the final screen.

Handles what the reporter uses: printable text (wrapping at `columns`, as a real terminal
does), \r, \n, cursor up (ESC[nA), erase line (ESC[K) and erase below (ESC[J). Colors are
dropped. A line that wrapped shows up as extra rows, which is the bug it exists to catch.
"""

import re

_CODE = re.compile(r"\x1b\[(\d*)([A-Za-z])")


def screen(output: str, columns: int = 200) -> list[str]:
    rows: list[list[str]] = [[]]
    row = col = 0
    pos = 0
    while pos < len(output):
        m = _CODE.match(output, pos)
        if m:
            n, op = int(m.group(1) or 1), m.group(2)
            if op == "A":
                row = max(0, row - n)
            elif op == "K":
                del rows[row][col:]
            elif op == "J":
                del rows[row][col:]
                del rows[row + 1 :]
            pos = m.end()
            continue
        ch = output[pos]
        pos += 1
        if ch == "\r":
            col = 0
        elif ch == "\n":
            row += 1
            col = 0
            if row == len(rows):
                rows.append([])
        else:
            if col == columns:  # the terminal wraps
                row, col = row + 1, 0
                if row == len(rows):
                    rows.append([])
            line = rows[row]
            line.extend(" " * (col - len(line)))
            if col < len(line):
                line[col] = ch
            else:
                line.append(ch)
            col += 1
    text = ["".join(r).rstrip() for r in rows]
    while text and not text[-1]:
        text.pop()
    return text
