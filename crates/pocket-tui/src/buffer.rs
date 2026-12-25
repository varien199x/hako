use std::fmt::Write as FmtWrite;
use std::io::{self, Write};

use unicode_width::UnicodeWidthChar;

use crate::term::Rgb;
use crate::theme::{Style, Theme, SPARK_BARS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub ch: char,
    pub fg: Rgb,
    pub bg: Rgb,
    pub bold: bool,
    pub dim: bool,
    pub italic: bool,
    pub continuation: bool,
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            ch: ' ',
            fg: Theme::TEXT,
            bg: Theme::BG,
            bold: false,
            dim: false,
            italic: false,
            continuation: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
}

impl Rect {
    pub const fn new(x: u16, y: u16, w: u16, h: u16) -> Self {
        Self { x, y, w, h }
    }

    pub const fn inner(self, pad_x: u16, pad_y: u16) -> Self {
        let w = self.w.saturating_sub(pad_x * 2);
        let h = self.h.saturating_sub(pad_y * 2);
        Self {
            x: self.x.saturating_add(pad_x),
            y: self.y.saturating_add(pad_y),
            w,
            h,
        }
    }
}

#[derive(Clone)]
pub struct Buffer {
    pub width: u16,
    pub height: u16,
    cells: Vec<Cell>,
}

impl Buffer {
    pub fn new(width: u16, height: u16) -> Self {
        Self {
            width,
            height,
            cells: vec![Cell::default(); width as usize * height as usize],
        }
    }

    pub fn resize(&mut self, width: u16, height: u16) {
        self.width = width;
        self.height = height;
        self.cells
            .resize(width as usize * height as usize, Cell::default());
        self.clear(Theme::BG);
    }

    pub fn clear(&mut self, bg: Rgb) {
        let blank = Cell {
            bg,
            ..Cell::default()
        };
        self.cells.fill(blank);
    }

    #[inline]
    fn idx(&self, x: u16, y: u16) -> Option<usize> {
        if x < self.width && y < self.height {
            Some(y as usize * self.width as usize + x as usize)
        } else {
            None
        }
    }

    pub fn set_cell(&mut self, x: u16, y: u16, ch: char, style: Style) {
        if let Some(i) = self.idx(x, y) {
            self.cells[i] = Cell {
                ch,
                fg: style.fg,
                bg: style.bg,
                bold: style.bold,
                dim: style.dim,
                italic: style.italic,
                continuation: false,
            };
        }
    }

    pub fn fill_rect(&mut self, r: Rect, bg: Rgb) {
        let blank = Cell {
            bg,
            ..Cell::default()
        };
        let y_end = r.y.saturating_add(r.h).min(self.height);
        let x_end = r.x.saturating_add(r.w).min(self.width);
        for y in r.y..y_end {
            let row = y as usize * self.width as usize;
            for x in r.x..x_end {
                self.cells[row + x as usize] = blank;
            }
        }
    }

    pub fn draw_box(&mut self, r: Rect, title: Option<&str>, border_fg: Rgb, bg: Rgb) {
        if r.w < 2 || r.h < 2 {
            return;
        }
        self.fill_rect(r, bg);
        let st = Style::new(border_fg, bg);
        let x0 = r.x;
        let y0 = r.y;
        let x1 = r.x + r.w - 1;
        let y1 = r.y + r.h - 1;

        self.set_cell(x0, y0, '╭', st);
        self.set_cell(x1, y0, '╮', st);
        self.set_cell(x0, y1, '╰', st);
        self.set_cell(x1, y1, '╯', st);

        for x in (x0 + 1)..x1 {
            self.set_cell(x, y0, '─', st);
            self.set_cell(x, y1, '─', st);
        }
        for y in (y0 + 1)..y1 {
            self.set_cell(x0, y, '│', st);
            self.set_cell(x1, y, '│', st);
        }

        if let Some(t) = title {
            if r.w > 6 {
                let label = format!(" {t} ");
                let title_style = Style::new(border_fg, bg).bold();
                self.put_str(x0 + 2, y0, &label, r.w.saturating_sub(4), title_style);
            }
        }
    }

    pub fn put_str(&mut self, x: u16, y: u16, text: &str, max_w: u16, style: Style) -> u16 {
        if y >= self.height || max_w == 0 {
            return 0;
        }
        let mut col = 0u16;
        for ch in text.chars() {
            if ch == '\n' || ch == '\r' || ch == '\t' {
                continue;
            }
            let cw = ch.width().unwrap_or(0) as u16;
            if cw == 0 {
                continue;
            }
            if col + cw > max_w {
                break;
            }
            let px = x.saturating_add(col);
            if px >= self.width {
                break;
            }
            self.set_cell(px, y, ch, style);
            if cw == 2 && px + 1 < self.width {
                if let Some(idx) = self.idx(px + 1, y) {
                    self.cells[idx] = Cell {
                        ch: ' ',
                        fg: style.fg,
                        bg: style.bg,
                        bold: style.bold,
                        dim: style.dim,
                        italic: style.italic,
                        continuation: true,
                    };
                }
            }
            col += cw;
        }
        col
    }

    pub fn draw_progress_bar(
        &mut self,
        x: u16,
        y: u16,
        w: u16,
        ratio: f64,
        fill_fg: Rgb,
        track_fg: Rgb,
        bg: Rgb,
    ) {
        if w == 0 || y >= self.height {
            return;
        }
        let filled = ((ratio.clamp(0.0, 1.0)) * w as f64).round() as u16;
        let fill_st = Style::new(fill_fg, bg);
        let track_st = Style::new(track_fg, bg);
        for i in 0..w {
            let (ch, st) = if i < filled {
                ('━', fill_st)
            } else {
                ('─', track_st)
            };
            self.set_cell(x + i, y, ch, st);
        }
    }

    pub fn draw_sparkline(&mut self, x: u16, y: u16, w: u16, values: &[f64], fg: Rgb, bg: Rgb) {
        if w == 0 || y >= self.height {
            return;
        }
        let st = Style::new(fg, bg);
        let dim_st = Style::new(Theme::BORDER, bg);
        if values.is_empty() {
            for i in 0..w {
                self.set_cell(x + i, y, '▁', dim_st);
            }
            return;
        }
        let slice = if values.len() > w as usize {
            &values[values.len() - w as usize..]
        } else {
            values
        };
        let max_v = slice.iter().copied().fold(1.0f64, f64::max);
        let pad = w as usize - slice.len();
        for i in 0..pad {
            self.set_cell(x + i as u16, y, '▁', dim_st);
        }
        for (i, &v) in slice.iter().enumerate() {
            let norm = (v / max_v).clamp(0.0, 1.0);
            let idx = ((norm * 7.0).round() as usize).min(7);
            self.set_cell(x + (pad + i) as u16, y, SPARK_BARS[idx], st);
        }
    }

    #[cfg(test)]
    pub fn to_plain_text(&self) -> String {
        let mut out = String::with_capacity((self.width as usize + 1) * self.height as usize);
        for y in 0..self.height {
            let row = y as usize * self.width as usize;
            for x in 0..self.width {
                let c = self.cells[row + x as usize];
                if !c.continuation {
                    out.push(c.ch);
                }
            }
            if y + 1 < self.height {
                out.push('\n');
            }
        }
        out
    }
}

/// Zero-flicker double-buffered differential ANSI truecolor renderer.
pub struct TerminalRenderer {
    prev: Buffer,
    pub curr: Buffer,
    frame_buf: String,
    force_full: bool,
}

impl TerminalRenderer {
    pub fn new(width: u16, height: u16) -> Self {
        Self {
            prev: Buffer::new(width, height),
            curr: Buffer::new(width, height),
            frame_buf: String::with_capacity(16384),
            force_full: true,
        }
    }

    pub fn resize(&mut self, width: u16, height: u16) {
        if self.curr.width != width || self.curr.height != height {
            self.prev.resize(width, height);
            self.curr.resize(width, height);
            self.force_full = true;
        }
    }

    pub fn flush<W: Write>(&mut self, out: &mut W, cursor_pos: Option<(u16, u16)>) -> io::Result<()> {
        self.frame_buf.clear();
        // Synchronized update start + hide cursor
        self.frame_buf.push_str("\x1b[?2026h\x1b[?25l");

        let mut last_fg: Option<Rgb> = None;
        let mut last_bg: Option<Rgb> = None;
        let mut last_bold = false;
        let mut last_dim = false;
        let mut last_italic = false;
        let mut last_cursor: Option<(u16, u16)> = None;

        for y in 0..self.curr.height {
            let row = y as usize * self.curr.width as usize;
            for x in 0..self.curr.width {
                let idx = row + x as usize;
                let cell = self.curr.cells[idx];
                if !self.force_full && cell == self.prev.cells[idx] {
                    continue;
                }
                if cell.continuation {
                    continue;
                }

                if last_cursor != Some((x, y)) {
                    let _ = write!(self.frame_buf, "\x1b[{};{}H", y + 1, x + 1);
                }

                if cell.bold != last_bold || cell.dim != last_dim || cell.italic != last_italic {
                    self.frame_buf.push_str("\x1b[0m");
                    last_fg = None;
                    last_bg = None;
                    if cell.bold {
                        self.frame_buf.push_str("\x1b[1m");
                    }
                    if cell.dim {
                        self.frame_buf.push_str("\x1b[2m");
                    }
                    if cell.italic {
                        self.frame_buf.push_str("\x1b[3m");
                    }
                    last_bold = cell.bold;
                    last_dim = cell.dim;
                    last_italic = cell.italic;
                }

                if last_fg != Some(cell.fg) {
                    let _ = write!(
                        self.frame_buf,
                        "\x1b[38;2;{};{};{}m",
                        cell.fg.r, cell.fg.g, cell.fg.b
                    );
                    last_fg = Some(cell.fg);
                }
                if last_bg != Some(cell.bg) {
                    let _ = write!(
                        self.frame_buf,
                        "\x1b[48;2;{};{};{}m",
                        cell.bg.r, cell.bg.g, cell.bg.b
                    );
                    last_bg = Some(cell.bg);
                }

                self.frame_buf.push(cell.ch);
                let adv = cell.ch.width().unwrap_or(1) as u16;
                last_cursor = Some((x.saturating_add(adv), y));
            }
        }

        self.frame_buf.push_str("\x1b[0m");
        if let Some((cx, cy)) = cursor_pos {
            let _ = write!(self.frame_buf, "\x1b[{};{}H\x1b[?25h", cy + 1, cx + 1);
        }
        self.frame_buf.push_str("\x1b[?2026l");

        out.write_all(self.frame_buf.as_bytes())?;
        out.flush()?;

        self.prev.cells.copy_from_slice(&self.curr.cells);
        self.force_full = false;
        Ok(())
    }
}
