//! Export utilities for decision-audit reports.

/// Convert a markdown report to standalone HTML.
///
/// Not yet wired into the Export UI buttons (stub), hence allow dead_code.
#[allow(dead_code)]
pub fn to_html(md: &str, title: &str) -> String {
    let mut html = String::new();
    html.push_str("<!DOCTYPE html>\n<html>\n<head>\n");
    html.push_str(&format!("<title>{}</title>\n", html_escape(title)));
    html.push_str("<meta charset=\"utf-8\">\n");
    html.push_str("<style>\n");
    html.push_str(DEFAULT_STYLE);
    html.push_str("</style>\n");
    html.push_str("</head>\n<body>\n");
    html.push_str(&markdown_to_html(md));
    html.push_str("</body>\n</html>\n");
    html
}

/// Default CSS styles for the HTML export.
///
/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
const DEFAULT_STYLE: &str = r#"
body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; line-height: 1.6; }
h1, h2, h3 { color: #1a1a2e; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
th, td { border: 1px solid #ddd; padding: 0.5rem; text-align: left; }
th { background: #f5f5f5; }
tr:nth-child(even) { background: #fafafa; }
code { background: #f4f4f4; padding: 0.1rem 0.3rem; border-radius: 3px; }
pre { background: #f4f4f4; padding: 1rem; overflow-x: auto; }
ul { padding-left: 1.5rem; }
blockquote { border-left: 4px solid #ccc; padding-left: 1rem; color: #666; }
img { max-width: 100%; height: auto; }
"#;

/// Simple HTML escaping.
///
/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Convert markdown to HTML (subset: headings, tables, lists, paragraphs).
///
/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
fn markdown_to_html(md: &str) -> String {
    let mut html = String::new();
    let mut in_list = false;
    let mut in_para = false;
    let mut in_table = false;
    let mut table_header_written = false; // Track if we've written the header row

    let lines: Vec<&str> = md.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        // Headings
        if let Some(rest) = trimmed.strip_prefix('#') {
            if in_table {
                html.push_str("</table>\n");
                in_table = false;
                table_header_written = false;
            }
            if in_list {
                html.push_str("</ul>\n");
                in_list = false;
            }
            if in_para {
                html.push_str("</p>\n");
                in_para = false;
            }
            let level = rest.chars().take_while(|&c| c == '#').count() + 1;
            let content = rest[level - 1..].trim();
            html.push_str(&format!(
                "<h{}>{}</h{}>\n",
                level,
                html_escape(content),
                level
            ));
            i += 1;
            continue;
        }

        // Tables
        if trimmed.starts_with('|') && trimmed.ends_with('|') {
            if in_list {
                html.push_str("</ul>\n");
                in_list = false;
            }
            if in_para {
                html.push_str("</p>\n");
                in_para = false;
            }
            if !in_table {
                html.push_str("<table>\n");
                in_table = true;
                table_header_written = false;
            }

            // A separator row is made only of dashes and colons in every
            // cell (Markdown alignment syntax), not merely containing "---".
            if is_separator_row(trimmed) {
                i += 1;
                continue;
            }

            let is_header = !table_header_written;
            html.push_str(&table_row_to_html(trimmed, is_header));
            table_header_written = true;
            i += 1;
            continue;
        }

        // Lists
        if trimmed.starts_with("- ") || trimmed.starts_with("* ") {
            if in_table {
                html.push_str("</table>\n");
                in_table = false;
                table_header_written = false;
            }
            if !in_list {
                html.push_str("<ul>\n");
                in_list = true;
            }
            if in_para {
                html.push_str("</p>\n");
                in_para = false;
            }
            html.push_str(&format!("<li>{}</li>\n", markdown_inline(&trimmed[2..])));
            i += 1;
            continue;
        }

        // Paragraphs
        if trimmed.is_empty() {
            if in_para {
                html.push_str("</p>\n");
                in_para = false;
            }
            if in_list {
                html.push_str("</ul>\n");
                in_list = false;
            }
            if in_table {
                html.push_str("</table>\n");
                in_table = false;
                table_header_written = false;
            }
        } else {
            // A non-table line ends any table immediately, even without a
            // blank line between them.
            if in_table {
                html.push_str("</table>\n");
                in_table = false;
                table_header_written = false;
            }
            if !in_para {
                html.push_str("<p>");
                in_para = true;
            } else {
                html.push(' ');
            }
            html.push_str(&markdown_inline(trimmed));
        }
        i += 1; // Increment for non-continue cases
    }

    if in_para {
        html.push_str("</p>\n");
    }
    if in_list {
        html.push_str("</ul>\n");
    }
    if in_table {
        html.push_str("</table>\n");
    }

    html
}

/// `true` when a table line is a Markdown alignment separator (`|---|---|`).
///
/// Every cell must be three or more dashes, optionally wrapped in colons.
/// Testing only for the substring `---` wrongly eats data rows such as
/// `| x---y | 2 |`.
fn is_separator_row(line: &str) -> bool {
    let cells: Vec<&str> = line
        .trim()
        .trim_start_matches('|')
        .trim_end_matches('|')
        .split('|')
        .map(str::trim)
        .collect();
    !cells.is_empty()
        && cells.iter().all(|c| {
            let c = c.trim_matches(':');
            c.len() >= 3 && c.chars().all(|ch| ch == '-')
        })
}

/// Convert a single table row to HTML.
///
/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
fn table_row_to_html(line: &str, is_header: bool) -> String {
    let inner = line.trim().trim_start_matches('|').trim_end_matches('|');
    let cells: Vec<&str> = inner.split('|').map(str::trim).collect();
    if cells.is_empty() || (cells.len() == 1 && cells[0].is_empty()) {
        return String::new();
    }

    let tag = if is_header { "th" } else { "td" };
    let mut row = String::new();
    row.push_str("<tr>");
    for cell in cells {
        row.push_str(&format!("<{}>{}</{}>\n", tag, markdown_inline(cell), tag));
    }
    row.push_str("</tr>");
    row
}

/// Convert a tiny inline-markdown subset to HTML.
///
/// A single left-to-right scan: each marker opens or closes its tag and is
/// never emitted as text; every actual input character is escaped exactly
/// once. A tag left open at end of input is closed there so the output is
/// always balanced.
///
/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
fn markdown_inline(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    let (mut bold, mut em, mut code) = (false, false, false);
    while !rest.is_empty() {
        let (open, close, marker, flag) = if rest.starts_with("**") {
            ("<strong>", "</strong>", "**", &mut bold)
        } else if rest.starts_with("__") {
            ("<em>", "</em>", "__", &mut em)
        } else if rest.starts_with('`') {
            ("<code>", "</code>", "`", &mut code)
        } else {
            let ch = rest.chars().next().unwrap();
            out.push_str(&html_escape(&ch.to_string()));
            rest = &rest[ch.len_utf8()..];
            continue;
        };
        if *flag {
            out.push_str(close);
        } else {
            out.push_str(open);
        }
        *flag = !*flag;
        rest = &rest[marker.len()..];
    }
    if bold {
        out.push_str("</strong>");
    }
    if em {
        out.push_str("</em>");
    }
    if code {
        out.push_str("</code>");
    }
    out
}

/// Generate SVG bar chart for attribution values.
///
/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
pub fn svg_bars(values: &[f32], labels: &[String]) -> String {
    if values.is_empty() {
        return String::new();
    }
    // Scale by the largest magnitude so a negative attribution is as visible
    // as a positive one, and draw it from the zero line leftwards.
    let max_abs = values.iter().fold(0.0f32, |a, &b| a.max(b.abs())).max(1e-6);
    let bar_height = 20;
    let bar_gap = 5;
    let label_width = 100;
    let chart_width = 400;
    let total_height = (bar_height + bar_gap) * values.len() as u32;

    let mut svg = format!(
        "<svg width=\"{}\" height=\"{}\" xmlns=\"http://www.w3.org/2000/svg\">\n",
        chart_width + label_width,
        total_height
    );
    for (i, &val) in values.iter().enumerate() {
        let label = labels.get(i).cloned().unwrap_or_else(|| format!("f{i}"));
        let y = (i as u32) * (bar_height + bar_gap);
        let width = ((val.abs() / max_abs) * chart_width as f32) as u32;
        let x = if val < 0.0 {
            label_width + chart_width - width
        } else {
            label_width
        };
        let fill = if val < 0.0 { "tomato" } else { "steelblue" };
        svg.push_str(&format!(
            "<text x=\"5\" y=\"{}\" font-family=\"monospace\" font-size=\"12\" fill=\"black\">{}</text>\n",
            y + bar_height - 4,
            html_escape(&label)
        ));
        svg.push_str(&format!(
            "<rect x=\"{x}\" y=\"{y}\" width=\"{width}\" height=\"{}\" fill=\"{fill}\"/>\n",
            bar_height - 2
        ));
    }
    svg.push_str("</svg>\n");
    svg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_bars_generates_valid_svg() {
        let values = vec![1.0, 0.5, 0.25];
        let labels = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let svg = svg_bars(&values, &labels);
        assert!(svg.contains("<svg"));
        assert!(svg.contains("<rect"));
        assert!(svg.contains("</svg>"));
    }

    #[test]
    fn markdown_to_html_handles_headings() {
        let md = "# Heading\n\n## Subheading\n\nText";
        let html = markdown_to_html(md);
        assert!(html.contains("<h1>Heading</h1>"));
        assert!(html.contains("<h2>Subheading</h2>"));
        assert!(html.contains("<p>Text</p>"));
    }

    #[test]
    fn markdown_to_html_handles_tables() {
        let md = "| A | B |\n|---|---|\n| 1 | 2 |";
        let html = markdown_to_html(md);
        assert!(html.contains("<table"));
        assert!(html.contains("<th>A</th>"));
        assert!(html.contains("<td>1</td>"));
    }

    #[test]
    fn markdown_to_html_handles_lists() {
        let md = "- Item 1\n- Item 2";
        let html = markdown_to_html(md);
        assert!(html.contains("<ul>"));
        assert!(html.contains("<li>Item 1</li>"));
        assert!(html.contains("<li>Item 2</li>"));
    }

    #[test]
    fn inline_markup_is_emitted_as_tags_not_escaped_text() {
        let html = markdown_to_html("- **Steps**: 12 and `code` and __em__");
        assert!(html.contains("<strong>Steps</strong>"), "{html}");
        assert!(html.contains("<code>code</code>"), "{html}");
        assert!(html.contains("<em>em</em>"), "{html}");
        assert!(!html.contains("&lt;strong&gt;"), "{html}");
    }

    #[test]
    fn unmatched_inline_marker_leaves_balanced_output() {
        let html = markdown_to_html("a **b");
        assert_eq!(
            html.matches("<strong>").count(),
            html.matches("</strong>").count(),
            "{html}"
        );
        assert!(html.contains('b'), "{html}");
        assert!(!html.contains("&lt;strong&gt;"), "{html}");
    }

    #[test]
    fn blank_line_closes_a_table() {
        let html = markdown_to_html("| A | B |\n|---|---|\n| 1 | 2 |\n\nafter");
        let table_end = html.find("</table>").expect("table closed");
        let para = html.find("<p>after</p>").expect("paragraph after table");
        assert!(table_end < para, "{html}");
        assert!(
            !html[..table_end].contains("<p>"),
            "paragraph leaked into table: {html}"
        );
    }

    #[test]
    fn separator_row_is_only_dashes_and_colons() {
        let html = markdown_to_html("| A | B |\n|---|---|\n| x---y | 2 |");
        assert!(html.contains("<td>x---y</td>"), "{html}");
    }

    #[test]
    fn empty_cells_keep_their_column_slot() {
        let html = markdown_to_html("| A | B | C |\n|---|---|---|\n| 1 |  | 3 |");
        assert!(html.contains("<td>1</td>"), "{html}");
        assert!(html.contains("<td></td>"), "{html}");
        assert!(html.contains("<td>3</td>"), "{html}");
    }

    #[test]
    fn svg_bars_handles_negative_values_and_mismatched_lengths() {
        let svg = svg_bars(&[1.0, -1.0], &["up".to_string(), "down".to_string()]);
        assert!(svg.contains("<svg"));
        assert!(svg.contains("<rect"), "{svg}");
        assert!(svg.contains("steelblue"));
        assert!(
            svg.contains("tomato"),
            "negative bar needs a distinct fill: {svg}"
        );

        let svg = svg_bars(&[1.0, 2.0, 3.0], &["a".to_string()]);
        assert!(svg.contains("a"));
        assert!(
            svg.contains("f1"),
            "missing label should be synthesized: {svg}"
        );
    }
}
