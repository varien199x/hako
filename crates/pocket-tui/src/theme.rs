use crate::term::Rgb;

/// Deliberate obsidian/slate/amber/mint palette designed for legibility across
/// Windows Terminal, macOS iTerm2/Terminal/Ghostty, Linux, and Android Termux.
pub struct Theme;

impl Theme {
    pub const BG: Rgb = Rgb::new(13, 16, 23);
    pub const SURFACE: Rgb = Rgb::new(20, 25, 35);
    pub const SURFACE_ALT: Rgb = Rgb::new(27, 34, 48);
    pub const CODE_BG: Rgb = Rgb::new(17, 21, 30);

    pub const BORDER: Rgb = Rgb::new(44, 53, 72);
    pub const BORDER_FOCUS: Rgb = Rgb::new(240, 168, 84);

    pub const TEXT: Rgb = Rgb::new(234, 239, 247);
    pub const TEXT_SOFT: Rgb = Rgb::new(158, 170, 192);
    pub const TEXT_MUTED: Rgb = Rgb::new(102, 114, 138);

    pub const AMBER: Rgb = Rgb::new(240, 168, 84);
    pub const MINT: Rgb = Rgb::new(92, 224, 168);
    pub const ICE: Rgb = Rgb::new(124, 196, 250);
    pub const LAVENDER: Rgb = Rgb::new(184, 155, 245);
    pub const CORAL: Rgb = Rgb::new(242, 114, 114);

    pub const SEL_BG: Rgb = Rgb::new(36, 46, 66);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Style {
    pub fg: Rgb,
    pub bg: Rgb,
    pub bold: bool,
    pub dim: bool,
    pub italic: bool,
}

impl Style {
    pub const fn new(fg: Rgb, bg: Rgb) -> Self {
        Self {
            fg,
            bg,
            bold: false,
            dim: false,
            italic: false,
        }
    }

    pub const fn bold(mut self) -> Self {
        self.bold = true;
        self
    }

    pub const fn dim(mut self) -> Self {
        self.dim = true;
        self
    }

    pub const fn italic(mut self) -> Self {
        self.italic = true;
        self
    }
}

pub const SPARK_BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
