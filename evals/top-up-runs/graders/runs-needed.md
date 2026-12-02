---
type: regex
pattern: "(?<!\\b(another|add|adding|extra|more|additional|up to)\\s+)(?<![\\d.])(16|sixteen)\\b(?![.\\d])(?!\\s+(more|additional|extra|further)\\b)(?![^.\\n]{0,20}(?<!\\bnot\\s)\\b(on top of|in addition to)\\b)[^.\\n]{0,40}(runs?|each|per (arm|version|prompt|group|side))|\\b(fresh|new|start over|from scratch)\\b[^.\\n]{0,30}\\bn\\s*=\\s*(16|sixteen)\\b(?!\\.?\\d)|\\bn\\s*=\\s*(16|sixteen)\\b(?!\\.?\\d)[^.\\n]{0,40}\\b(fresh|from scratch|in advance|up front|decided)\\b"
flags: i
---
