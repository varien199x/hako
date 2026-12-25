use pocket_engine::hub::CURATED_CATALOG;
use unicode_width::UnicodeWidthStr;

use crate::app::{App, ModelsTab, Overlay, Role};
use crate::buffer::{Buffer, Rect};
use crate::markdown::{render_markdown, StyledLine, StyledSpan};
use crate::pals::BUILTIN_PALS;
use crate::theme::{Style, Theme};

const SPINNER: [char; 8] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧'];

/// Render the entire PocketRS interface into `buf`.
/// Automatically switches between Desktop Split-Pane (`w >= 96`) and Mobile Portrait (`w < 96`,
/// e.g. Android Termux on phones). Returns the optional hardware cursor `(x, y)` in the composer.
pub fn draw(buf: &mut Buffer, app: &App) -> Option<(u16, u16)> {
    buf.clear(Theme::BG);
    let w = buf.width;
    let h = buf.height;
    if w < 24 || h < 10 {
        buf.put_str(1, 1, "PocketRS (terminal too small)", w.saturating_sub(2), Style::new(Theme::AMBER, Theme::BG));
        return None;
    }

    let is_mobile = w < 96;

    // 1. Top Header Bar (1 row on desktop, 2 rows on mobile to hold compact telemetry)
    let header_h = if is_mobile { 2 } else { 1 };
    draw_header(buf, app, Rect::new(0, 0, w, header_h), is_mobile);

    // 2. Footer status / shortcut bar (1 row at bottom)
    let footer_y = h - 1;
    draw_footer(buf, app, Rect::new(0, footer_y, w, 1), is_mobile);

    // 3. Composer area (3 rows above footer)
    let composer_h = 3u16;
    let composer_y = footer_y.saturating_sub(composer_h);

    // 4. Main workspace rect between header and footer
    let body_y = header_h;
    let body_h = footer_y.saturating_sub(body_y);

    let (chat_rect, composer_rect) = if is_mobile {
        (
            Rect::new(0, body_y, w, composer_y.saturating_sub(body_y)),
            Rect::new(0, composer_y, w, composer_h),
        )
    } else {
        let side_w = 30u16;
        let main_w = w.saturating_sub(side_w + 1);
        draw_sidebar(buf, app, Rect::new(w.saturating_sub(side_w), body_y, side_w, body_h));
        (
            Rect::new(0, body_y, main_w, composer_y.saturating_sub(body_y)),
            Rect::new(0, composer_y, main_w, composer_h),
        )
    };

    draw_chat(buf, app, chat_rect);
    let cursor = draw_composer(buf, app, composer_rect);

    // 5. Modal Overlay if active
    if app.overlay != Overlay::None {
        draw_overlay(buf, app, Rect::new(0, 0, w, h));
        return None;
    }

    cursor
}

fn draw_header(buf: &mut Buffer, app: &App, r: Rect, is_mobile: bool) {
    buf.fill_rect(r, Theme::SURFACE);

    let mut x = r.x + 1;
    x += buf.put_str(x, r.y, "◆ PocketRS", r.w, Style::new(Theme::AMBER, Theme::SURFACE).bold());
    x += buf.put_str(x, r.y, "  ", r.w.saturating_sub(x), Style::new(Theme::TEXT_MUTED, Theme::SURFACE));

    if let Some(ref m) = app.loaded_model {
        let pill = format!("{} [{}]", truncate_str(&m.model_name, 26), m.quantization);
        x += buf.put_str(x, r.y, &pill, r.w.saturating_sub(x), Style::new(Theme::TEXT, Theme::SURFACE).bold());
        if !is_mobile {
            let load_info = format!("  mmap {:.1}ms · {}", m.load_time_ms, app.chat_template);
            x += buf.put_str(x, r.y, &load_info, r.w.saturating_sub(x), Style::new(Theme::TEXT_MUTED, Theme::SURFACE));
        }
    } else {
        x += buf.put_str(x, r.y, "No model loaded", r.w.saturating_sub(x), Style::new(Theme::TEXT_MUTED, Theme::SURFACE));
    }

    // Right-aligned live status badge
    let spin = SPINNER[(app.tick as usize) % SPINNER.len()];
    let (badge, badge_color) = if app.is_generating {
        (format!("{spin} {:.1} tok/s ", app.live_decode_tps), Theme::MINT)
    } else if app.is_loading {
        (format!("{spin} Loading "), Theme::AMBER)
    } else if app.is_benchmarking {
        (format!("{spin} Benching "), Theme::ICE)
    } else if app.download_status.is_some() {
        (format!("{spin} Pulling "), Theme::ICE)
    } else {
        (format!("● {} ", app.device.simd_isa), Theme::MINT)
    };

    let bw = badge.width() as u16;
    if r.w > x + bw + 1 {
        buf.put_str(r.x + r.w - bw, r.y, &badge, bw, Style::new(badge_color, Theme::SURFACE).bold());
    }

    // Compact second telemetry row in mobile portrait mode
    if is_mobile && r.h >= 2 {
        let y2 = r.y + 1;
        let kv_pct = if app.kv_max > 0 {
            (app.kv_used * 100) / app.kv_max
        } else {
            0
        };
        let info = format!(
            " Pal:{} · KV:{}/{} ({}%) · {:.1}t/s",
            app.active_pal().badge,
            app.kv_used,
            app.kv_max,
            kv_pct,
            app.live_decode_tps
        );
        buf.put_str(r.x, y2, &info, r.w, Style::new(Theme::TEXT_SOFT, Theme::SURFACE));
    }
}

fn draw_footer(buf: &mut Buffer, app: &App, r: Rect, is_mobile: bool) {
    buf.fill_rect(r, Theme::SURFACE);
    let hints = if is_mobile {
        "^M Models  ^P Pals  ^B Bench  ^S Params  ^Q Quit"
    } else {
        " ^M Models  ^P Pals  ^S Params  ^B Bench  ^L Clear  Esc Stop  F1 Help  ^Q Quit"
    };

    let hw = hints.width() as u16;
    if r.w > hw + 12 {
        let status_max = r.w - hw - 2;
        buf.put_str(
            r.x + 1,
            r.y,
            &truncate_str(&app.status_line, status_max as usize),
            status_max,
            Style::new(Theme::TEXT_SOFT, Theme::SURFACE),
        );
        buf.put_str(
            r.x + r.w - hw,
            r.y,
            hints,
            hw,
            Style::new(Theme::TEXT_MUTED, Theme::SURFACE),
        );
    } else {
        buf.put_str(r.x + 1, r.y, hints, r.w.saturating_sub(1), Style::new(Theme::TEXT_MUTED, Theme::SURFACE));
    }
}

fn draw_sidebar(buf: &mut Buffer, app: &App, r: Rect) {
    buf.fill_rect(r, Theme::BG);
    let mut y = r.y;

    // Card 1: Telemetry & Speed Sparkline
    if y + 7 <= r.y + r.h {
        let card = Rect::new(r.x, y, r.w, 7);
        buf.draw_box(card, Some("ENGINE"), Theme::BORDER, Theme::SURFACE);
        let inner = card.inner(2, 1);

        let speed_str = format!("{:>5.1} tok/s", app.live_decode_tps);
        buf.put_str(inner.x, inner.y, "Decode", 10, Style::new(Theme::TEXT_MUTED, Theme::SURFACE));
        buf.put_str(
            inner.x + inner.w.saturating_sub(speed_str.len() as u16),
            inner.y,
            &speed_str,
            speed_str.len() as u16,
            Style::new(Theme::MINT, Theme::SURFACE).bold(),
        );

        let prefill_str = format!("{:>5.1} tok/s", app.last_prefill_tps);
        buf.put_str(inner.x, inner.y + 1, "Prefill", 10, Style::new(Theme::TEXT_MUTED, Theme::SURFACE));
        buf.put_str(
            inner.x + inner.w.saturating_sub(prefill_str.len() as u16),
            inner.y + 1,
            &prefill_str,
            prefill_str.len() as u16,
            Style::new(Theme::ICE, Theme::SURFACE),
        );

        let ttft_str = format!("{:>5.0} ms", app.last_ttft_ms);
        buf.put_str(inner.x, inner.y + 2, "TTFT", 10, Style::new(Theme::TEXT_MUTED, Theme::SURFACE));
        buf.put_str(
            inner.x + inner.w.saturating_sub(ttft_str.len() as u16),
            inner.y + 2,
            &ttft_str,
            ttft_str.len() as u16,
            Style::new(Theme::TEXT_SOFT, Theme::SURFACE),
        );

        buf.draw_sparkline(
            inner.x,
            inner.y + 4,
            inner.w,
            &app.tps_history,
            Theme::MINT,
            Theme::SURFACE,
        );
        y += 7;
    }

    // Card 2: Context & Device Memory
    if y + 8 <= r.y + r.h {
        let card = Rect::new(r.x, y, r.w, 8);
        buf.draw_box(card, Some("MEMORY & DEVICE"), Theme::BORDER, Theme::SURFACE);
        let inner = card.inner(2, 1);

        let kv_ratio = if app.kv_max > 0 {
            app.kv_used as f64 / app.kv_max as f64
        } else {
            0.0
        };
        let kv_label = format!("KV {}/{}", app.kv_used, app.kv_max);
        buf.put_str(inner.x, inner.y, &kv_label, inner.w, Style::new(Theme::TEXT_SOFT, Theme::SURFACE));
        buf.draw_progress_bar(
            inner.x,
            inner.y + 1,
            inner.w,
            kv_ratio,
            if kv_ratio > 0.85 { Theme::CORAL } else { Theme::AMBER },
            Theme::BORDER,
            Theme::SURFACE,
        );

        let ram_line = format!(
            "RAM {:.1}/{:.1} GB",
            app.device.available_ram_gb(),
            app.device.total_ram_gb()
        );
        buf.put_str(inner.x, inner.y + 3, &ram_line, inner.w, Style::new(Theme::TEXT_MUTED, Theme::SURFACE));
        let isa_line = format!("{} · {}T", app.device.simd_isa, app.active_threads);
        buf.put_str(inner.x, inner.y + 4, &isa_line, inner.w, Style::new(Theme::ICE, Theme::SURFACE));

        let fit = app
            .loaded_model
            .as_ref()
            .map(|m| app.device.fit_label(m.file_size_bytes))
            .unwrap_or("Ready");
        let fit_col = match fit {
            "Fast Fit" | "Good Fit" => Theme::MINT,
            "Tight" => Theme::AMBER,
            "Too Large" => Theme::CORAL,
            _ => Theme::TEXT_MUTED,
        };
        buf.put_str(
            inner.x,
            inner.y + 5,
            &format!("Tier: {} · {fit}", app.device.arch),
            inner.w,
            Style::new(fit_col, Theme::SURFACE),
        );
        y += 8;
    }

    // Card 3: Active Pal & Sampling
    if y + 7 <= r.y + r.h {
        let card = Rect::new(r.x, y, r.w, r.y + r.h - y);
        buf.draw_box(card, Some("PAL & SAMPLING"), Theme::BORDER, Theme::SURFACE);
        let inner = card.inner(2, 1);

        let pal = app.active_pal();
        buf.put_str(inner.x, inner.y, pal.name, inner.w, Style::new(Theme::AMBER, Theme::SURFACE).bold());
        buf.put_str(inner.x, inner.y + 1, pal.badge, inner.w, Style::new(Theme::TEXT_MUTED, Theme::SURFACE));

        if inner.h >= 5 {
            let s1 = format!("temp {:.2}  top-p {:.2}", app.params.temperature, app.params.top_p);
            let s2 = format!("top-k {:<3}  min-p {:.2}", app.params.top_k, app.params.min_p);
            let s3 = format!("rep {:.2}   max {}", app.params.repeat_penalty, app.params.max_tokens);
            buf.put_str(inner.x, inner.y + 3, &s1, inner.w, Style::new(Theme::TEXT_SOFT, Theme::SURFACE));
            buf.put_str(inner.x, inner.y + 4, &s2, inner.w, Style::new(Theme::TEXT_SOFT, Theme::SURFACE));
            if inner.h >= 6 {
                buf.put_str(inner.x, inner.y + 5, &s3, inner.w, Style::new(Theme::TEXT_SOFT, Theme::SURFACE));
            }
        }
    }
}

fn draw_chat(buf: &mut Buffer, app: &App, r: Rect) {
    buf.fill_rect(r, Theme::BG);
    if r.w < 10 || r.h < 3 {
        return;
    }

    let inner = Rect::new(r.x + 1, r.y, r.w.saturating_sub(2), r.h);
    let content_w = inner.w.saturating_sub(3) as usize;

    let mut lines: Vec<StyledLine> = Vec::new();
    for msg in &app.messages {
        let (rail_col, label, label_col) = match msg.role {
            Role::User => (Theme::AMBER, "You", Theme::AMBER),
            Role::Assistant => (
                Theme::MINT,
                app.loaded_model
                    .as_ref()
                    .map(|m| m.model_name.as_str())
                    .unwrap_or("Pocket"),
                Theme::MINT,
            ),
            Role::SystemNotice => (Theme::ICE, "PocketRS", Theme::ICE),
        };

        // Turn header line
        lines.push(StyledLine {
            bg: Theme::BG,
            spans: vec![
                StyledSpan {
                    text: "▎ ".into(),
                    style: Style::new(rail_col, Theme::BG).bold(),
                },
                StyledSpan {
                    text: truncate_str(label, content_w.min(36)),
                    style: Style::new(label_col, Theme::BG).bold(),
                },
            ],
        });

        // Message body rendered as wrapped markdown
        let body = if msg.content.is_empty() && msg.role == Role::Assistant && app.is_generating {
            format!("{} thinking...", SPINNER[(app.tick as usize) % SPINNER.len()])
        } else {
            msg.content.clone()
        };

        let rendered = render_markdown(&body, content_w, Theme::BG);
        for mut l in rendered {
            let mut spans = Vec::with_capacity(l.spans.len() + 1);
            spans.push(StyledSpan {
                text: "▎ ".into(),
                style: Style::new(rail_col, Theme::BG),
            });
            spans.append(&mut l.spans);
            lines.push(StyledLine { spans, bg: l.bg });
        }

        if let Some(ref meta) = msg.meta {
            lines.push(StyledLine {
                bg: Theme::BG,
                spans: vec![
                    StyledSpan {
                        text: "  ".into(),
                        style: Style::new(Theme::TEXT_MUTED, Theme::BG),
                    },
                    StyledSpan {
                        text: meta.clone(),
                        style: Style::new(Theme::TEXT_MUTED, Theme::BG).dim(),
                    },
                ],
            });
        }
        lines.push(StyledLine::empty(Theme::BG));
    }

    let total = lines.len();
    let view_h = inner.h as usize;
    let max_scroll = total.saturating_sub(view_h);
    let scroll_back = app.scroll_from_bottom.min(max_scroll);
    let start = total.saturating_sub(view_h + scroll_back);
    let end = (start + view_h).min(total);

    for (row_i, line) in lines[start..end].iter().enumerate() {
        let y = inner.y + row_i as u16;
        let mut x = inner.x;
        let max_x = inner.x + inner.w;
        for sp in &line.spans {
            if x >= max_x {
                break;
            }
            let adv = buf.put_str(x, y, &sp.text, max_x - x, sp.style);
            x = x.saturating_add(adv);
        }
    }

    // Subtle scroll indicator when scrolled up
    if scroll_back > 0 {
        let ind = format!(" ↑ {scroll_back} lines ");
        let iw = ind.width() as u16;
        if r.w > iw + 2 {
            buf.put_str(
                r.x + r.w - iw - 1,
                r.y,
                &ind,
                iw,
                Style::new(Theme::AMBER, Theme::SURFACE_ALT).bold(),
            );
        }
    }
}

fn draw_composer(buf: &mut Buffer, app: &App, r: Rect) -> Option<(u16, u16)> {
    let border_col = if app.is_generating {
        Theme::MINT
    } else if app.overlay == Overlay::None {
        Theme::BORDER_FOCUS
    } else {
        Theme::BORDER
    };

    let title = if app.is_generating {
        "GENERATING · Esc to stop"
    } else {
        "MESSAGE · Enter to send · /help"
    };

    buf.draw_box(r, Some(title), border_col, Theme::SURFACE_ALT);
    let inner = r.inner(2, 1);
    if inner.w < 4 || inner.h == 0 {
        return None;
    }

    let prompt_prefix = "› ";
    buf.put_str(
        inner.x,
        inner.y,
        prompt_prefix,
        2,
        Style::new(Theme::AMBER, Theme::SURFACE_ALT).bold(),
    );

    let text_x = inner.x + 2;
    let text_w = inner.w.saturating_sub(2) as usize;

    if app.input.is_empty() {
        let placeholder = if app.loaded_model.is_some() {
            "Ask anything offline..."
        } else {
            "Press Ctrl+M to load a GGUF or type /models"
        };
        buf.put_str(
            text_x,
            inner.y,
            placeholder,
            text_w as u16,
            Style::new(Theme::TEXT_MUTED, Theme::SURFACE_ALT).italic(),
        );
        return Some((text_x, inner.y));
    }

    // Horizontal scrolling window for long single-line input
    let before_cursor = &app.input[..app.cursor_idx];
    let cursor_col = before_cursor.width();
    let scroll_x = cursor_col.saturating_sub(text_w.saturating_sub(1));

    let mut visible = String::new();
    let mut skipped = 0usize;
    for ch in app.input.chars() {
        let cw = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
        if skipped < scroll_x {
            skipped += cw;
            continue;
        }
        visible.push(ch);
    }

    buf.put_str(
        text_x,
        inner.y,
        &visible,
        text_w as u16,
        Style::new(Theme::TEXT, Theme::SURFACE_ALT),
    );
    let cx = text_x + (cursor_col.saturating_sub(scroll_x)) as u16;
    Some((cx.min(text_x + text_w as u16), inner.y))
}

fn draw_overlay(buf: &mut Buffer, app: &App, full: Rect) {
    let mw = full.w.saturating_sub(4).min(78);
    let mh = full.h.saturating_sub(4).min(22);
    let modal = Rect::new((full.w - mw) / 2, (full.h - mh) / 2, mw, mh);

    match app.overlay {
        Overlay::Models { tab, selected } => {
            buf.draw_box(modal, Some("MODEL LIBRARY (Tab switch · Enter load/pull · t synthetic · Esc)"), Theme::AMBER, Theme::SURFACE);
            let inner = modal.inner(2, 1);

            let local_st = if tab == ModelsTab::Local {
                Style::new(Theme::BG, Theme::AMBER).bold()
            } else {
                Style::new(Theme::TEXT_SOFT, Theme::SURFACE_ALT)
            };
            let cat_st = if tab == ModelsTab::Catalog {
                Style::new(Theme::BG, Theme::AMBER).bold()
            } else {
                Style::new(Theme::TEXT_SOFT, Theme::SURFACE_ALT)
            };
            let t1 = format!(" Local ({}) ", app.local_models.len());
            let t2 = format!(" HuggingFace Catalog ({}) ", CURATED_CATALOG.len());
            let w1 = buf.put_str(inner.x, inner.y, &t1, inner.w, local_st);
            buf.put_str(inner.x + w1 + 1, inner.y, &t2, inner.w.saturating_sub(w1 + 1), cat_st);

            let list_y = inner.y + 2;
            let list_h = inner.h.saturating_sub(4) as usize;

            match tab {
                ModelsTab::Local => {
                    if app.local_models.is_empty() {
                        buf.put_str(
                            inner.x,
                            list_y,
                            "No .gguf files found in ./models or ~/.pocketrs/models",
                            inner.w,
                            Style::new(Theme::TEXT_MUTED, Theme::SURFACE),
                        );
                        buf.put_str(
                            inner.x,
                            list_y + 2,
                            "Press Tab for Hugging Face Catalog, or `t` for a synthetic Q4_K model.",
                            inner.w,
                            Style::new(Theme::ICE, Theme::SURFACE),
                        );
                    } else {
                        for (i, m) in app.local_models.iter().take(list_h).enumerate() {
                            let bg = if i == selected { Theme::SEL_BG } else { Theme::SURFACE };
                            buf.fill_rect(Rect::new(inner.x, list_y + i as u16, inner.w, 1), bg);
                            let fit = app.device.fit_label(m.file_size_bytes);
                            let line = format!(
                                "{} {:<28} {:<6} {:>6.0}MB  {}",
                                if i == selected { "▸" } else { " " },
                                truncate_str(&m.file_name, 28),
                                m.quantization,
                                m.file_size_bytes as f64 / (1024.0 * 1024.0),
                                fit
                            );
                            buf.put_str(
                                inner.x,
                                list_y + i as u16,
                                &line,
                                inner.w,
                                Style::new(if i == selected { Theme::TEXT } else { Theme::TEXT_SOFT }, bg),
                            );
                        }
                    }
                }
                ModelsTab::Catalog => {
                    for (i, e) in CURATED_CATALOG.iter().take(list_h).enumerate() {
                        let bg = if i == selected { Theme::SEL_BG } else { Theme::SURFACE };
                        buf.fill_rect(Rect::new(inner.x, list_y + i as u16, inner.w, 1), bg);
                        let fit = if app.device.total_ram_gb() as f32 >= e.min_ram_gb {
                            "Fits"
                        } else {
                            "Tight"
                        };
                        let line = format!(
                            "{} {:<24} {:<6} {:>4}MB  {:<5} {}",
                            if i == selected { "▸" } else { " " },
                            truncate_str(e.name, 24),
                            e.quant,
                            e.size_mb,
                            fit,
                            e.tagline
                        );
                        buf.put_str(
                            inner.x,
                            list_y + i as u16,
                            &line,
                            inner.w,
                            Style::new(if i == selected { Theme::TEXT } else { Theme::TEXT_SOFT }, bg),
                        );
                    }
                }
            }

            let foot_y = modal.y + modal.h - 2;
            buf.put_str(
                inner.x,
                foot_y,
                "Models dir: ~/.pocketrs/models · Press r to rescan · t for instant offline test model",
                inner.w,
                Style::new(Theme::TEXT_MUTED, Theme::SURFACE),
            );
        }
        Overlay::Pals { selected } => {
            buf.draw_box(modal, Some("PALS / PERSONAS (Enter select · Esc close)"), Theme::AMBER, Theme::SURFACE);
            let inner = modal.inner(2, 1);
            for (i, pal) in BUILTIN_PALS.iter().enumerate() {
                let bg = if i == selected { Theme::SEL_BG } else { Theme::SURFACE };
                buf.fill_rect(Rect::new(inner.x, inner.y + i as u16, inner.w, 1), bg);
                let marker = if i == app.pal_idx { "●" } else if i == selected { "▸" } else { " " };
                let line = format!("{marker} {:<20} [{}]", pal.name, pal.badge);
                buf.put_str(
                    inner.x,
                    inner.y + i as u16,
                    &line,
                    inner.w,
                    Style::new(if i == selected { Theme::AMBER } else { Theme::TEXT }, bg),
                );
            }
            if let Some(pal) = BUILTIN_PALS.get(selected) {
                let preview_y = inner.y + BUILTIN_PALS.len() as u16 + 1;
                buf.put_str(inner.x, preview_y, "System Prompt:", inner.w, Style::new(Theme::TEXT_MUTED, Theme::SURFACE).bold());
                let prompt_txt = if pal.system_prompt.is_empty() {
                    "(none — raw model completion)"
                } else {
                    pal.system_prompt
                };
                let wrapped = render_markdown(prompt_txt, inner.w as usize, Theme::SURFACE);
                for (k, wl) in wrapped.iter().take(4).enumerate() {
                    let mut x = inner.x;
                    for sp in &wl.spans {
                        x += buf.put_str(x, preview_y + 1 + k as u16, &sp.text, inner.w.saturating_sub(x - inner.x), sp.style);
                    }
                }
            }
        }
        Overlay::Params { selected } => {
            buf.draw_box(modal, Some("SAMPLING PARAMETERS (←/→ adjust · r reset · Esc)"), Theme::AMBER, Theme::SURFACE);
            let inner = modal.inner(2, 1);
            let rows = [
                ("Temperature", format!("{:.2}", app.params.temperature), "0.0 = greedy deterministic, 0.7 = balanced"),
                ("Top-P", format!("{:.2}", app.params.top_p), "Nucleus probability mass cutoff"),
                ("Top-K", format!("{}", app.params.top_k), "Limit sampling pool to top K tokens"),
                ("Min-P", format!("{:.2}", app.params.min_p), "Drop tokens below min_p × top prob"),
                ("Repeat Penalty", format!("{:.2}", app.params.repeat_penalty), "Penalize recent token repetition"),
                ("Max Tokens", format!("{}", app.params.max_tokens), "Maximum generated tokens per turn"),
            ];
            for (i, (name, val, desc)) in rows.iter().enumerate() {
                let y = inner.y + (i * 2) as u16;
                if y + 1 >= modal.y + modal.h - 1 {
                    break;
                }
                let bg = if i == selected { Theme::SEL_BG } else { Theme::SURFACE };
                buf.fill_rect(Rect::new(inner.x, y, inner.w, 1), bg);
                let line = format!(
                    "{} {:<16} ◂ {:>6} ▸   {}",
                    if i == selected { "▸" } else { " " },
                    name,
                    val,
                    desc
                );
                buf.put_str(
                    inner.x,
                    y,
                    &line,
                    inner.w,
                    Style::new(if i == selected { Theme::AMBER } else { Theme::TEXT }, bg),
                );
            }
        }
        Overlay::Bench => {
            buf.draw_box(modal, Some("ON-DEVICE BENCHMARK (r re-run · Esc close)"), Theme::ICE, Theme::SURFACE);
            let inner = modal.inner(2, 1);
            if app.is_benchmarking {
                let spin = SPINNER[(app.tick as usize) % SPINNER.len()];
                buf.put_str(
                    inner.x,
                    inner.y + 1,
                    &format!("{spin} Running quantized prefill + decode benchmark on {}...", app.device.simd_isa),
                    inner.w,
                    Style::new(Theme::ICE, Theme::SURFACE).bold(),
                );
            } else if let Some(ref rep) = app.last_bench {
                let lines = [
                    ("Model", format!("{} ({} · {})", rep.model_name, rep.architecture, rep.quantization), Theme::TEXT),
                    ("Size / mmap Load", format!("{:.1} MB · {:.2} ms", rep.file_size_mb, rep.load_time_ms), Theme::AMBER),
                    ("Prefill Speed", format!("{:.1} tok/s ({} tok, TTFT {:.1} ms)", rep.prefill_tps, rep.prefill_tokens, rep.ttft_ms), Theme::ICE),
                    ("Decode Speed", format!("{:.1} tok/s ({} tok)", rep.decode_tps, rep.decode_tokens), Theme::MINT),
                    ("Est. Weight BW", format!("{:.2} GB/s", rep.est_bandwidth_gb_s), Theme::TEXT_SOFT),
                    ("Backend", format!("Pure-Rust Custom Engine · {} · {} threads", rep.simd_isa, rep.threads), Theme::LAVENDER),
                    ("Device Tier", app.device.tier.label().to_owned(), Theme::TEXT_SOFT),
                ];
                for (i, (k, v, col)) in lines.iter().enumerate() {
                    let y = inner.y + i as u16 * 2;
                    if y >= modal.y + modal.h - 1 {
                        break;
                    }
                    buf.put_str(inner.x, y, &format!("{k:<18}"), 18, Style::new(Theme::TEXT_MUTED, Theme::SURFACE));
                    buf.put_str(inner.x + 18, y, v, inner.w.saturating_sub(18), Style::new(*col, Theme::SURFACE).bold());
                }
            }
        }
        Overlay::Help => {
            buf.draw_box(modal, Some("POCKETRS SHORTCUTS & COMMANDS (Esc close)"), Theme::AMBER, Theme::SURFACE);
            let inner = modal.inner(2, 1);
            let items = [
                ("Ctrl+M  /models", "Open Model Library (local GGUFs + HuggingFace pull)"),
                ("Ctrl+P  /pal", "Switch active Persona (Pal) system prompt"),
                ("Ctrl+S  /params", "Tune temperature, top-p, top-k, min-p, max tokens"),
                ("Ctrl+B  /bench", "Run live prefill/decode/bandwidth benchmark"),
                ("Ctrl+L  /clear", "Clear chat transcript and F16 KV-cache"),
                ("PgUp/PgDn ↑/↓", "Scroll conversation history"),
                ("Esc / Ctrl+C", "Stop active generation or cancel download"),
                ("/load <path>", "Load any local .gguf path via zero-copy mmap"),
                ("/pull <id>", "Download curated model (e.g. /pull smollm2-135m)"),
            ];
            for (i, (k, v)) in items.iter().enumerate() {
                let y = inner.y + i as u16;
                if y >= modal.y + modal.h - 1 {
                    break;
                }
                buf.put_str(inner.x, y, &format!("{k:<18}"), 18, Style::new(Theme::AMBER, Theme::SURFACE).bold());
                buf.put_str(inner.x + 18, y, v, inner.w.saturating_sub(18), Style::new(Theme::TEXT_SOFT, Theme::SURFACE));
            }
        }
        Overlay::None => {}
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_owned();
    }
    if max_chars <= 1 {
        return "…".into();
    }
    let mut out: String = s.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{ModelsTab, Overlay};

    #[test]
    fn renders_cleanly_at_desktop_and_mobile_phone_widths() {
        let mut app = App::new(None, Vec::new(), Some(512), Some(2));

        // Desktop 110x26
        let mut desktop = Buffer::new(110, 26);
        let cur = draw(&mut desktop, &app);
        assert!(cur.is_some());
        let text = desktop.to_plain_text();
        println!("=== DESKTOP 110x26 ===\n{text}");
        assert!(text.contains("PocketRS"));
        assert!(text.contains("ENGINE"));
        assert!(text.contains("MEMORY & DEVICE"));

        // Android Termux portrait phone 52x22
        let mut phone = Buffer::new(52, 22);
        let cur_m = draw(&mut phone, &app);
        assert!(cur_m.is_some());
        let mtext = phone.to_plain_text();
        println!("=== PHONE TERMUX 52x22 ===\n{mtext}");
        assert!(mtext.contains("PocketRS"));
        assert!(mtext.contains("KV:"));
        assert!(!mtext.contains("MEMORY & DEVICE")); // sidebar collapsed on phone!

        // Model library overlay renders cleanly at phone width
        app.overlay = Overlay::Models {
            tab: ModelsTab::Catalog,
            selected: 0,
        };
        draw(&mut phone, &app);
        let modal_text = phone.to_plain_text();
        assert!(modal_text.contains("SmolLM2"));
    }
}
