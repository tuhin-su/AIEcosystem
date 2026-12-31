//! Terminal Markdown renderer with ANSI styling and visible-width word wrapping.

const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const ITALIC: &str = "\x1b[3m";
const UNDERLINE: &str = "\x1b[4m";
const STRIKE: &str = "\x1b[9m";
const CYAN: &str = "\x1b[36m";
const YELLOW: &str = "\x1b[33m";
const MAGENTA: &str = "\x1b[35m";
const BLUE: &str = "\x1b[34m";
const BRIGHT_WHITE: &str = "\x1b[97m";

/// Renders Markdown text into ANSI-styled terminal lines wrapped to `width` columns.
pub fn render_markdown(input: &str, width: usize) -> Vec<String> {
    let w = width.max(24);
    let mut out = Vec::new();
    let lines: Vec<&str> = input.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        // Fenced code block: ```lang or ~~~
        if let Some((fence_ch, fence_len, lang)) = parse_fence_start(trimmed) {
            let label = if lang.is_empty() { "code" } else { lang };
            let bar_len = w.saturating_sub(label.chars().count() + 5).max(3);
            out.push(format!(
                "{DIM}┌─ {CYAN}{label}{RESET}{DIM} {}{RESET}",
                "─".repeat(bar_len)
            ));
            i += 1;
            let code_w = w.saturating_sub(2).max(16);
            while i < lines.len() {
                let code_line = lines[i];
                if is_fence_end(code_line.trim(), fence_ch, fence_len) {
                    i += 1;
                    break;
                }
                let expanded = code_line.replace('\t', "    ");
                if expanded.is_empty() {
                    out.push(format!("{DIM}│{RESET}"));
                } else {
                    for wrapped in wrap_plain_chars(&expanded, code_w) {
                        out.push(format!("{DIM}│{RESET} {BRIGHT_WHITE}{wrapped}{RESET}"));
                    }
                }
                i += 1;
            }
            out.push(format!("{DIM}└{}{RESET}", "─".repeat(w.saturating_sub(1).max(4))));
            continue;
        }

        // Blank line
        if trimmed.is_empty() {
            if !out.last().is_some_and(|l: &String| l.is_empty()) {
                out.push(String::new());
            }
            i += 1;
            continue;
        }

        // Horizontal rule
        if is_horizontal_rule(trimmed) {
            out.push(format!("{DIM}{}{RESET}", "─".repeat(w.min(80))));
            i += 1;
            continue;
        }

        // Headings (# .. ######)
        if let Some((level, text)) = parse_heading(trimmed) {
            let inline = render_inline(text);
            let styled = match level {
                1 => format!("{BOLD}{CYAN}{inline}{RESET}"),
                2 => format!("{BOLD}{BLUE}{inline}{RESET}"),
                3 => format!("{BOLD}{MAGENTA}{inline}{RESET}"),
                _ => format!("{BOLD}{YELLOW}{inline}{RESET}"),
            };
            for wrapped in wrap_ansi_line(&styled, w, "") {
                out.push(wrapped);
            }
            if level == 1 {
                let rule_w = visible_len(text).clamp(8, w.min(60));
                out.push(format!("{DIM}{CYAN}{}{RESET}", "━".repeat(rule_w)));
            }
            i += 1;
            continue;
        }

        // Markdown table (header + separator row)
        if trimmed.starts_with('|')
            && i + 1 < lines.len()
            && is_table_separator(lines[i + 1].trim())
        {
            let mut table_rows = Vec::new();
            table_rows.push(parse_table_row(trimmed));
            i += 2; // skip header and separator
            while i < lines.len() && lines[i].trim().starts_with('|') {
                table_rows.push(parse_table_row(lines[i].trim()));
                i += 1;
            }
            render_table(&table_rows, w, &mut out);
            continue;
        }

        // Blockquote (> ...)
        if let Some(quote_text) = trimmed.strip_prefix('>') {
            let text = quote_text.strip_prefix(' ').unwrap_or(quote_text);
            let styled = format!("{ITALIC}{DIM}{}", render_inline(text));
            let prefix = format!("{MAGENTA}▎{RESET} ");
            for wrapped in wrap_ansi_with_prefix(&styled, w, &prefix, &prefix) {
                out.push(wrapped);
            }
            i += 1;
            continue;
        }

        // List item (-, *, +, or 1.)
        if let Some((indent_cols, marker, body)) = parse_list_item(line) {
            let indent = " ".repeat(indent_cols);
            let first_prefix = format!("{indent}{CYAN}{marker}{RESET} ");
            let cont_indent_len = indent_cols + visible_len(&marker) + 1;
            let cont_prefix = " ".repeat(cont_indent_len);
            let styled_body = render_inline(body);
            for wrapped in wrap_ansi_with_prefix(&styled_body, w, &first_prefix, &cont_prefix) {
                out.push(wrapped);
            }
            i += 1;
            continue;
        }

        // Normal paragraph line
        let styled = render_inline(line);
        for wrapped in wrap_ansi_line(&styled, w, "") {
            out.push(wrapped);
        }
        i += 1;
    }

    // Trim trailing empty lines
    while out.last().is_some_and(String::is_empty) {
        out.pop();
    }
    out
}

fn parse_fence_start(trimmed: &str) -> Option<(char, usize, &str)> {
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == first).count();
    if count < 3 {
        return None;
    }
    let rest = trimmed[count..].trim();
    if first == '`' && rest.contains('`') {
        return None;
    }
    Some((first, count, rest))
}

fn is_fence_end(trimmed: &str, ch: char, min_len: usize) -> bool {
    let count = trimmed.chars().take_while(|&c| c == ch).count();
    count >= min_len && trimmed[count..].trim().is_empty()
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    let chars: Vec<char> = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if chars.len() < 3 {
        return false;
    }
    let first = chars[0];
    (first == '-' || first == '*' || first == '_') && chars.iter().all(|&c| c == first)
}

fn parse_heading(trimmed: &str) -> Option<(usize, &str)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.starts_with(' ') && !rest.is_empty() {
        return None;
    }
    Some((hashes, rest.trim()))
}

fn is_table_separator(trimmed: &str) -> bool {
    if !trimmed.contains('-') || !trimmed.starts_with('|') {
        return false;
    }
    trimmed
        .trim_matches('|')
        .split('|')
        .all(|cell| {
            let c = cell.trim();
            !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':' || ch == ' ')
        })
}

fn parse_table_row(trimmed: &str) -> Vec<String> {
    let inner = trimmed.strip_prefix('|').unwrap_or(trimmed);
    let inner = inner.strip_suffix('|').unwrap_or(inner);
    inner.split('|').map(|c| c.trim().to_string()).collect()
}

fn render_table(rows: &[Vec<String>], width: usize, out: &mut Vec<String>) {
    if rows.is_empty() {
        return;
    }
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    if cols == 0 {
        return;
    }
    let mut col_widths = vec![3usize; cols];
    for row in rows {
        for (idx, cell) in row.iter().enumerate() {
            col_widths[idx] = col_widths[idx].max(visible_len(cell));
        }
    }
    // Cap column widths if total exceeds terminal width
    let overhead = cols * 3 + 1;
    let avail = width.saturating_sub(overhead).max(cols * 3);
    let sum: usize = col_widths.iter().sum();
    if sum > avail {
        for cw in &mut col_widths {
            *cw = ((*cw * avail) / sum.max(1)).max(3);
        }
    }

    for (r_idx, row) in rows.iter().enumerate() {
        let mut line = String::from(&format!("{DIM}│{RESET}"));
        for (c_idx, cw) in col_widths.iter().enumerate() {
            let raw = row.get(c_idx).map(String::as_str).unwrap_or("");
            let cell_plain = truncate_plain(raw, *cw);
            let pad = cw.saturating_sub(visible_len(&cell_plain));
            let rendered = render_inline(&cell_plain);
            if r_idx == 0 {
                line.push_str(&format!(" {BOLD}{CYAN}{rendered}{RESET}{} {DIM}│{RESET}", " ".repeat(pad)));
            } else {
                line.push_str(&format!(" {rendered}{} {DIM}│{RESET}", " ".repeat(pad)));
            }
        }
        out.push(line);
        if r_idx == 0 {
            let mut sep = String::from(&format!("{DIM}├"));
            for (c_idx, cw) in col_widths.iter().enumerate() {
                sep.push_str(&"─".repeat(cw + 2));
                sep.push(if c_idx + 1 == cols { '┤' } else { '┼' });
            }
            sep.push_str(RESET);
            out.push(sep);
        }
    }
}

fn parse_list_item(line: &str) -> Option<(usize, String, &str)> {
    let leading_spaces = line.chars().take_while(|&c| c == ' ').count();
    let trimmed = &line[leading_spaces..];
    let indent_cols = (leading_spaces / 2) * 2;

    for bullet in ["- ", "* ", "+ "] {
        if let Some(rest) = trimmed.strip_prefix(bullet) {
            if let Some(task) = rest.strip_prefix("[ ] ") {
                return Some((indent_cols, "☐".to_string(), task));
            }
            if let Some(task) = rest
                .strip_prefix("[x] ")
                .or_else(|| rest.strip_prefix("[X] "))
            {
                return Some((indent_cols, "☑".to_string(), task));
            }
            let sym = if indent_cols == 0 { "•" } else { "◦" };
            return Some((indent_cols, sym.to_string(), rest));
        }
    }

    let digits_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len > 0 && digits_len <= 4 {
        let after = &trimmed[digits_len..];
        if let Some(rest) = after.strip_prefix(". ") {
            return Some((indent_cols, format!("{}.", &trimmed[..digits_len]), rest));
        }
    }
    None
}

/// Renders inline Markdown (`code`, **bold**, *italic*, ~~strike~~, [text](url)).
pub fn render_inline(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    let mut i = 0;

    while i < len {
        // Escaped punctuation
        if chars[i] == '\\' && i + 1 < len {
            out.push(chars[i + 1]);
            i += 2;
            continue;
        }

        // Inline code: `...`
        if chars[i] == '`'
            && let Some(end) = find_closing_char(&chars, i + 1, '`')
        {
            let code: String = chars[i + 1..end].iter().collect();
            out.push_str(YELLOW);
            out.push_str(&code);
            out.push_str(RESET);
            i = end + 1;
            continue;
        }

        // Bold: **...** or __...__
        if i + 1 < len
            && ((chars[i] == '*' && chars[i + 1] == '*')
                || (chars[i] == '_' && chars[i + 1] == '_'))
            && let Some(end) = find_closing_pair(&chars, i + 2, chars[i])
        {
            let inner: String = chars[i + 2..end].iter().collect();
            out.push_str(BOLD);
            out.push_str(&render_inline(&inner));
            out.push_str("\x1b[22m");
            i = end + 2;
            continue;
        }

        // Strikethrough: ~~...~~
        if i + 1 < len
            && chars[i] == '~'
            && chars[i + 1] == '~'
            && let Some(end) = find_closing_pair(&chars, i + 2, '~')
        {
            let inner: String = chars[i + 2..end].iter().collect();
            out.push_str(STRIKE);
            out.push_str(&inner);
            out.push_str("\x1b[29m");
            i = end + 2;
            continue;
        }

        // Italic: *...* or _..._
        if (chars[i] == '*' || chars[i] == '_')
            && i + 1 < len
            && !chars[i + 1].is_whitespace()
            && let Some(end) = find_closing_char(&chars, i + 1, chars[i])
            && end > i + 1
        {
            let inner: String = chars[i + 1..end].iter().collect();
            out.push_str(ITALIC);
            out.push_str(&inner);
            out.push_str("\x1b[23m");
            i = end + 1;
            continue;
        }

        // Link: [label](url)
        if chars[i] == '['
            && let Some(close_br) = find_closing_char(&chars, i + 1, ']')
            && close_br + 1 < len
            && chars[close_br + 1] == '('
            && let Some(close_par) = find_closing_char(&chars, close_br + 2, ')')
        {
            let label: String = chars[i + 1..close_br].iter().collect();
            let url: String = chars[close_br + 2..close_par].iter().collect();
            out.push_str(UNDERLINE);
            out.push_str(CYAN);
            out.push_str(&label);
            out.push_str(RESET);
            if !url.is_empty() && url != label {
                out.push_str(&format!(" {DIM}({url}){RESET}"));
            }
            i = close_par + 1;
            continue;
        }

        out.push(chars[i]);
        i += 1;
    }

    out
}

fn find_closing_char(chars: &[char], start: usize, target: char) -> Option<usize> {
    (start..chars.len()).find(|&idx| chars[idx] == target)
}

fn find_closing_pair(chars: &[char], start: usize, target: char) -> Option<usize> {
    let mut i = start;
    while i + 1 < chars.len() {
        if chars[i] == target && chars[i + 1] == target {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Counts visible characters ignoring ANSI CSI escape sequences.
pub fn visible_len(s: &str) -> usize {
    let mut count = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for esc in chars.by_ref() {
                if esc.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            count += 1;
        }
    }
    count
}

fn truncate_plain(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let mut out: String = s.chars().take(keep).collect();
    out.push('…');
    out
}

fn wrap_plain_chars(s: &str, max_width: usize) -> Vec<String> {
    let w = max_width.max(8);
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut cur_len = 0usize;
    for ch in s.chars() {
        if cur_len >= w {
            lines.push(std::mem::take(&mut cur));
            cur_len = 0;
        }
        cur.push(ch);
        cur_len += 1;
    }
    if !cur.is_empty() || lines.is_empty() {
        lines.push(cur);
    }
    lines
}

fn wrap_ansi_with_prefix(
    styled: &str,
    total_width: usize,
    first_prefix: &str,
    cont_prefix: &str,
) -> Vec<String> {
    let first_w = total_width.saturating_sub(visible_len(first_prefix)).max(12);
    let cont_w = total_width.saturating_sub(visible_len(cont_prefix)).max(12);
    let wrapped = wrap_ansi_line_widths(styled, first_w, cont_w);
    wrapped
        .into_iter()
        .enumerate()
        .map(|(idx, line)| {
            let pfx = if idx == 0 { first_prefix } else { cont_prefix };
            format!("{pfx}{line}{RESET}")
        })
        .collect()
}

pub fn wrap_ansi_line(styled: &str, width: usize, prefix: &str) -> Vec<String> {
    let w = width.saturating_sub(visible_len(prefix)).max(12);
    wrap_ansi_line_widths(styled, w, w)
        .into_iter()
        .map(|line| format!("{prefix}{line}{RESET}"))
        .collect()
}

/// Tokenizes an ANSI string into words/spaces while preserving active ANSI SGR sequences.
fn wrap_ansi_line_widths(styled: &str, first_w: usize, cont_w: usize) -> Vec<String> {
    let mut tokens: Vec<(String, usize, bool)> = Vec::new(); // (text, visible_len, is_ws)
    let mut active_sgr = String::new();
    let mut cur = String::new();
    let mut cur_vis = 0usize;
    let mut cur_ws: Option<bool> = None;

    let mut chars = styled.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            let mut seq = String::from("\x1b[");
            chars.next();
            for esc in chars.by_ref() {
                seq.push(esc);
                if esc.is_ascii_alphabetic() {
                    break;
                }
            }
            if seq == RESET {
                active_sgr.clear();
            } else if seq.ends_with('m') {
                active_sgr.push_str(&seq);
            }
            cur.push_str(&seq);
            continue;
        }
        let is_ws = c.is_whitespace();
        if let Some(prev_ws) = cur_ws
            && prev_ws != is_ws
            && !cur.is_empty()
        {
            tokens.push((std::mem::take(&mut cur), cur_vis, prev_ws));
            cur_vis = 0;
        }
        cur_ws = Some(is_ws);
        cur.push(c);
        cur_vis += 1;
    }
    if !cur.is_empty() {
        tokens.push((cur, cur_vis, cur_ws.unwrap_or(false)));
    }

    let mut lines = Vec::new();
    let mut line = String::new();
    let mut line_vis = 0usize;
    let mut limit = first_w;

    for (tok, tok_vis, is_ws) in tokens {
        if line_vis > 0 && line_vis + tok_vis > limit {
            lines.push(std::mem::take(&mut line));
            line_vis = 0;
            limit = cont_w;
            if is_ws {
                continue;
            }
        }
        if tok_vis > limit && !is_ws {
            // Break overlong word across lines
            for ch in tok.chars() {
                if ch == '\x1b' {
                    line.push(ch);
                    continue;
                }
                if line_vis >= limit {
                    lines.push(std::mem::take(&mut line));
                    line_vis = 0;
                    limit = cont_w;
                }
                line.push(ch);
                line_vis += 1;
            }
            continue;
        }
        line.push_str(&tok);
        line_vis += tok_vis;
    }
    if !line.is_empty() || lines.is_empty() {
        lines.push(line);
    }
    let _ = active_sgr;
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_headings_lists_code_and_tables() {
        let md = "\
# Title
Some **bold** and `code` and *italic*.

- First item
- [x] Done task

```rust
fn main() {
    println!(\"hi\");
}
```

| Model | Role |
|---|---|
| qwen3 | thinking |
";
        let lines = render_markdown(md, 60);
        let joined = lines.join("\n");
        assert!(joined.contains("Title"));
        assert!(joined.contains("bold"));
        assert!(joined.contains("code"));
        assert!(joined.contains("•"));
        assert!(joined.contains("☑"));
        assert!(joined.contains("rust"));
        assert!(joined.contains("fn main()"));
        assert!(joined.contains("qwen3"));
    }

    #[test]
    fn wraps_long_paragraphs_within_width() {
        let md = "This is a very long sentence that should definitely wrap cleanly across multiple lines without exceeding the terminal column budget.";
        let lines = render_markdown(md, 36);
        assert!(lines.len() >= 3);
        for l in &lines {
            assert!(visible_len(l) <= 36, "line too wide: {}", visible_len(l));
        }
    }
}
