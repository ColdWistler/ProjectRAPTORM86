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

            // Check if this is a separator row (|---|---|)
            let is_separator = trimmed.contains("---") || trimmed.contains("===");

            if is_separator {
                // This is a separator row - the previous row was the header
                // We'll handle this by marking the previous row as header
                // For now, just skip separator rows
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
        } else {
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

/// Convert a single table row to HTML.
///
/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
fn table_row_to_html(line: &str, is_header: bool) -> String {
    let cells: Vec<&str> = line
        .split('|')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if cells.is_empty() {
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

/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
fn markdown_inline(text: &str) -> String {
    // Bold
    let mut result = text.replace("**", "<strong>").replace("**", "</strong>");
    result = result.replace("__", "<em>").replace("__", "</em>");
    result = result.replace("`", "<code>").replace("`", "</code>");
    html_escape(&result)
}

/// Generate SVG bar chart for attribution values.
///
/// Not yet wired into the Export UI (stub), hence allow dead_code.
#[allow(dead_code)]
pub fn svg_bars(values: &[f32], labels: &[String]) -> String {
    if values.is_empty() || labels.is_empty() {
        return String::new();
    }

    let max_val = values
        .iter()
        .fold(f32::NEG_INFINITY, |a, &b| a.max(b))
        .max(1e-6);
    let bar_height = 20;
    let bar_gap = 5;
    let label_width = 100;
    let chart_width = 400;
    let total_height = (bar_height + bar_gap) * values.len() as u32;

    let mut svg = String::new();
    svg.push_str(&format!(
        "<svg width=\"{}\" height=\"{}\" xmlns=\"http://www.w3.org/2000/svg\">\n",
        chart_width + label_width,
        total_height
    ));

    for (i, (&val, label)) in values.iter().zip(labels.iter()).enumerate() {
        let y = (i as u32) * (bar_height + bar_gap);
        let bar_width = ((val / max_val.max(1e-6)) * chart_width as f32) as u32;

        svg.push_str(&format!(
            "<text x=\"5\" y=\"{}\" font-family=\"monospace\" font-size=\"12\" fill=\"black\">{}</text>\n",
            y + bar_height - 4, html_escape(label)
        ));
        svg.push_str(&format!(
            "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"steelblue\"/>\n",
            label_width,
            y,
            bar_width,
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
}
