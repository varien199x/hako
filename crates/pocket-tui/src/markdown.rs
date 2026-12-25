use unicode_width::UnicodeWidthChar;

use crate::term::Rgb;
use crate::theme::{Style, Theme};

#[derive(Clone, Debug)]
pub struct StyledSpan {
    pub text: String,
    pub style: Style,
}

#[derive(Clone, Debug)]
pub struct StyledLine {
    pub spans: Vec<StyledSpan>,
    pub bg: Rgb,
}

impl StyledLine {
    pub fn empty(bg: Rgb) -> Self {
        Self {
            spans: Vec::new(),
            bg,
        }
    }

    pub fn single(text: impl Into<String>, style: Style) -> Self {
        Self {
            bg: style.bg,
            spans: vec![StyledSpan {
                text: text.into(),
                style,
            }],
        }
    }
}

/// Render streaming markdown (headings, lists, **bold**, `inline code`, fenced ```code```,
/// and dimmed `<think>...</think>` reasoning blocks) wrapped cleanly to `max_width` columns.
pub fn render_markdown(text: &str, max_width: usize, base_bg: Rgb) -> Vec<StyledLine> {
    let w = max_width.max(12);
    let mut out = Vec::new();
    let mut in_code = false;
    let mut in_think = false;

    for raw_line in text.split('\n') {
        let line = raw_line.trim_end_matches('\r');

        // Handle `<think>` / `</think>` reasoning sections (Qwen3 / R1 models)
        if line.contains("<think>") && !in_code {
            in_think = true;
            let after = line.replace("<think>", "");
            out.push(StyledLine::single(
                "▸ reasoning",
                Style::new(Theme::LAVENDER, base_bg).dim().italic(),
            ));
            if !after.trim().is_empty() {
                push_wrapped_styled(
                    &after,
                    w,
                    Style::new(Theme::LAVENDER, base_bg).dim().italic(),
                    "  ",
                    &mut out,
                );
            }
            continue;
        }
        if line.contains("</think>") && in_think {
            let before = line.replace("</think>", "");
            if !before.trim().is_empty() {
                push_wrapped_styled(
                    &before,
                    w,
                    Style::new(Theme::LAVENDER, base_bg).dim().italic(),
                    "  ",
                    &mut out,
                );
            }
            in_think = false;
            continue;
        }

        if in_think {
            push_wrapped_styled(
                line,
                w,
                Style::new(Theme::LAVENDER, base_bg).dim().italic(),
                "  ",
                &mut out,
            );
            continue;
        }

        // Fenced code blocks
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if !in_code {
                in_code = true;
                let lang = rest.trim();
                let header = if lang.is_empty() {
                    "─── code ".to_owned()
                } else {
                    format!("─── {lang} ")
                };
                out.push(StyledLine::single(
                    header,
                    Style::new(Theme::ICE, Theme::CODE_BG).dim(),
                ));
            } else {
                in_code = false;
                out.push(StyledLine::single(
                    "────────",
                    Style::new(Theme::BORDER, base_bg),
                ));
            }
            continue;
        }

        if in_code {
            push_wrapped_styled(
                line,
                w,
                Style::new(Theme::ICE, Theme::CODE_BG),
                " ",
                &mut out,
            );
            continue;
        }

        if line.trim().is_empty() {
            out.push(StyledLine::empty(base_bg));
            continue;
        }

        // Headings
        if let Some(h) = trimmed
            .strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            push_wrapped_styled(h, w, Style::new(Theme::AMBER, base_bg).bold(), "", &mut out);
            continue;
        }

        // Bullet lists
        if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            let spans = parse_inline(item, Style::new(Theme::TEXT, base_bg), base_bg);
            wrap_spans_with_prefix(
                &spans,
                w,
                StyledSpan {
                    text: "• ".into(),
                    style: Style::new(Theme::AMBER, base_bg),
                },
                "  ",
                base_bg,
                &mut out,
            );
            continue;
        }

        // Standard paragraph with inline **bold** and `code`
        let spans = parse_inline(line, Style::new(Theme::TEXT, base_bg), base_bg);
        wrap_spans_with_prefix(
            &spans,
            w,
            StyledSpan {
                text: String::new(),
                style: Style::new(Theme::TEXT, base_bg),
            },
            "",
            base_bg,
            &mut out,
        );
    }

    if out.is_empty() {
        out.push(StyledLine::empty(base_bg));
    }
    out
}

fn parse_inline(line: &str, base: Style, bg: Rgb) -> Vec<StyledSpan> {
    let mut spans = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut cur = String::new();
    let mut bold = base.bold;
    let mut code = false;

    let flush = |cur: &mut String, bold: bool, code: bool, spans: &mut Vec<StyledSpan>| {
        if !cur.is_empty() {
            let st = if code {
                Style::new(Theme::ICE, Theme::CODE_BG)
            } else if bold {
                Style::new(base.fg, bg).bold()
            } else {
                base
            };
            spans.push(StyledSpan {
                text: std::mem::take(cur),
                style: st,
            });
        }
    };

    while i < bytes.len() {
        if bytes[i] == b'`' {
            flush(&mut cur, bold, code, &mut spans);
            code = !code;
            i += 1;
            continue;
        }
        if !code && i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'*' {
            flush(&mut cur, bold, code, &mut spans);
            bold = !bold;
            i += 2;
            continue;
        }
        let ch = line[i..].chars().next().unwrap();
        cur.push(ch);
        i += ch.len_utf8();
    }
    flush(&mut cur, bold, code, &mut spans);
    spans
}

fn push_wrapped_styled(
    text: &str,
    max_w: usize,
    style: Style,
    prefix: &str,
    out: &mut Vec<StyledLine>,
) {
    let p_len = prefix.chars().map(|c| c.width().unwrap_or(1)).sum::<usize>();
    let avail = max_w.saturating_sub(p_len).max(4);
    let mut current = String::from(prefix);
    let mut col = 0usize;

    for ch in text.chars() {
        let cw = ch.width().unwrap_or(0);
        if col + cw > avail && col > 0 {
            out.push(StyledLine::single(current, style));
            current = String::from(prefix);
            col = 0;
        }
        current.push(ch);
        col += cw;
    }
    out.push(StyledLine::single(current, style));
}

fn wrap_spans_with_prefix(
    spans: &[StyledSpan],
    max_w: usize,
    first_prefix: StyledSpan,
    cont_prefix: &str,
    bg: Rgb,
    out: &mut Vec<StyledLine>,
) {
    let mut line_spans: Vec<StyledSpan> = Vec::new();
    let mut col = 0usize;

    if !first_prefix.text.is_empty() {
        col = first_prefix
            .text
            .chars()
            .map(|c| c.width().unwrap_or(1))
            .sum();
        line_spans.push(first_prefix);
    }

    for sp in spans {
        // Word-aware wrapping across spans
        let mut word = String::new();
        let mut word_w = 0usize;
        let mut chars = sp.text.chars().peekable();
        while let Some(ch) = chars.next() {
            let cw = ch.width().unwrap_or(0);
            word.push(ch);
            word_w += cw;

            let is_break = ch == ' ' || chars.peek().is_none() || word_w >= max_w;
            if is_break {
                if col + word_w > max_w && col > 0 {
                    out.push(StyledLine {
                        spans: std::mem::take(&mut line_spans),
                        bg,
                    });
                    if !cont_prefix.is_empty() {
                        line_spans.push(StyledSpan {
                            text: cont_prefix.to_owned(),
                            style: Style::new(Theme::TEXT, bg),
                        });
                        col = cont_prefix.len();
                    } else {
                        col = 0;
                    }
                    let trimmed = word.trim_start().to_owned();
                    word_w = trimmed.chars().map(|c| c.width().unwrap_or(0)).sum();
                    word = trimmed;
                }
                if !word.is_empty() {
                    if let Some(last) = line_spans.last_mut() {
                        if last.style == sp.style {
                            last.text.push_str(&word);
                        } else {
                            line_spans.push(StyledSpan {
                                text: std::mem::take(&mut word),
                                style: sp.style,
                            });
                        }
                    } else {
                        line_spans.push(StyledSpan {
                            text: std::mem::take(&mut word),
                            style: sp.style,
                        });
                    }
                    col += word_w;
                }
                word.clear();
                word_w = 0;
            }
        }
    }

    if !line_spans.is_empty() {
        out.push(StyledLine {
            spans: line_spans,
            bg,
        });
    }
}
