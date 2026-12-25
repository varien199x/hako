use std::io::{self, Write};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Rgb {
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyCode {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Esc,
    Tab,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    PageUp,
    PageDown,
    F(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct KeyModifiers {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyEvent {
    pub code: KeyCode,
    pub modifiers: KeyModifiers,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermEvent {
    Key(KeyEvent),
    Resize(u16, u16),
}

/// RAII raw-mode & alternate-screen guard for Windows, macOS, Linux, and Android Termux.
pub struct TerminalGuard {
    #[cfg(windows)]
    orig_in_mode: u32,
    #[cfg(windows)]
    orig_out_mode: u32,
    #[cfg(unix)]
    orig_termios: libc::termios,
}

impl TerminalGuard {
    pub fn enter() -> io::Result<Self> {
        #[cfg(windows)]
        {
            use winapi::um::consoleapi::{GetConsoleMode, SetConsoleMode};
            use winapi::um::processenv::GetStdHandle;
            use winapi::um::winbase::{STD_INPUT_HANDLE, STD_OUTPUT_HANDLE};
            use winapi::um::wincon::{
                ENABLE_ECHO_INPUT, ENABLE_LINE_INPUT, ENABLE_PROCESSED_INPUT,
                ENABLE_PROCESSED_OUTPUT, ENABLE_VIRTUAL_TERMINAL_PROCESSING, ENABLE_WINDOW_INPUT,
            };

            let h_in = unsafe { GetStdHandle(STD_INPUT_HANDLE) };
            let h_out = unsafe { GetStdHandle(STD_OUTPUT_HANDLE) };
            let mut orig_in = 0u32;
            let mut orig_out = 0u32;
            unsafe {
                GetConsoleMode(h_in, &mut orig_in);
                GetConsoleMode(h_out, &mut orig_out);
                let new_in = (orig_in & !(ENABLE_ECHO_INPUT | ENABLE_LINE_INPUT | ENABLE_PROCESSED_INPUT))
                    | ENABLE_WINDOW_INPUT;
                let new_out = orig_out | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
                SetConsoleMode(h_in, new_in);
                SetConsoleMode(h_out, new_out);
            }
            let mut out = io::stdout();
            out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")?;
            out.flush()?;
            Ok(Self {
                orig_in_mode: orig_in,
                orig_out_mode: orig_out,
            })
        }

        #[cfg(unix)]
        {
            let mut orig: libc::termios = unsafe { std::mem::zeroed() };
            if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut orig) } != 0 {
                return Err(io::Error::last_os_error());
            }
            let mut raw = orig;
            unsafe { libc::cfmakeraw(&mut raw) };
            raw.c_cc[libc::VMIN] = 0;
            raw.c_cc[libc::VTIME] = 0;
            if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &raw) } != 0 {
                return Err(io::Error::last_os_error());
            }
            let mut out = io::stdout();
            out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")?;
            out.flush()?;
            Ok(Self { orig_termios: orig })
        }
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b[0m\x1b[?25h\x1b[?1049l");
        let _ = out.flush();

        #[cfg(windows)]
        unsafe {
            use winapi::um::consoleapi::SetConsoleMode;
            use winapi::um::processenv::GetStdHandle;
            use winapi::um::winbase::{STD_INPUT_HANDLE, STD_OUTPUT_HANDLE};
            SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), self.orig_in_mode);
            SetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), self.orig_out_mode);
        }

        #[cfg(unix)]
        unsafe {
            libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &self.orig_termios);
        }
    }
}

pub fn terminal_size() -> io::Result<(u16, u16)> {
    #[cfg(windows)]
    {
        use winapi::um::processenv::GetStdHandle;
        use winapi::um::winbase::STD_OUTPUT_HANDLE;
        use winapi::um::wincon::{GetConsoleScreenBufferInfo, CONSOLE_SCREEN_BUFFER_INFO};
        let mut info: CONSOLE_SCREEN_BUFFER_INFO = unsafe { std::mem::zeroed() };
        if unsafe { GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &mut info) } != 0 {
            let w = (info.srWindow.Right - info.srWindow.Left + 1).max(20) as u16;
            let h = (info.srWindow.Bottom - info.srWindow.Top + 1).max(10) as u16;
            return Ok((w, h));
        }
        Ok((100, 30))
    }

    #[cfg(unix)]
    {
        let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
        if unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) } == 0
            && ws.ws_col > 0
            && ws.ws_row > 0
        {
            return Ok((ws.ws_col, ws.ws_row));
        }
        Ok((100, 30))
    }
}

/// Poll for a terminal event up to `timeout`.
pub fn poll_event(timeout: Duration) -> io::Result<Option<TermEvent>> {
    #[cfg(windows)]
    {
        use winapi::um::consoleapi::{GetNumberOfConsoleInputEvents, ReadConsoleInputW};
        use winapi::um::processenv::GetStdHandle;
        use winapi::um::winbase::STD_INPUT_HANDLE;
        use winapi::um::wincon::{
            INPUT_RECORD, KEY_EVENT, LEFT_ALT_PRESSED, LEFT_CTRL_PRESSED, RIGHT_ALT_PRESSED,
            RIGHT_CTRL_PRESSED, SHIFT_PRESSED, WINDOW_BUFFER_SIZE_EVENT,
        };
        use winapi::um::winuser::{
            VK_BACK, VK_DELETE, VK_DOWN, VK_END, VK_ESCAPE, VK_F1, VK_HOME, VK_LEFT, VK_NEXT,
            VK_PRIOR, VK_RETURN, VK_RIGHT, VK_TAB, VK_UP,
        };

        let h_in = unsafe { GetStdHandle(STD_INPUT_HANDLE) };
        let deadline = std::time::Instant::now() + timeout;

        loop {
            let mut count = 0u32;
            unsafe { GetNumberOfConsoleInputEvents(h_in, &mut count) };
            if count > 0 {
                let mut rec: INPUT_RECORD = unsafe { std::mem::zeroed() };
                let mut read = 0u32;
                if unsafe { ReadConsoleInputW(h_in, &mut rec, 1, &mut read) } != 0 && read > 0 {
                    match rec.EventType {
                        WINDOW_BUFFER_SIZE_EVENT => {
                            if let Ok((w, h)) = terminal_size() {
                                return Ok(Some(TermEvent::Resize(w, h)));
                            }
                        }
                        KEY_EVENT => {
                            let ke = unsafe { rec.Event.KeyEvent() };
                            if ke.bKeyDown == 0 {
                                continue;
                            }
                            let st = ke.dwControlKeyState;
                            let ctrl = (st & (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED)) != 0;
                            let alt = (st & (LEFT_ALT_PRESSED | RIGHT_ALT_PRESSED)) != 0;
                            let shift = (st & SHIFT_PRESSED) != 0;
                            let mods = KeyModifiers { ctrl, alt, shift };
                            let vk = ke.wVirtualKeyCode as i32;
                            let ch_u16 = unsafe { *ke.uChar.UnicodeChar() };

                            let code = match vk {
                                VK_RETURN => Some(KeyCode::Enter),
                                VK_BACK => Some(KeyCode::Backspace),
                                VK_DELETE => Some(KeyCode::Delete),
                                VK_ESCAPE => Some(KeyCode::Esc),
                                VK_TAB => Some(KeyCode::Tab),
                                VK_UP => Some(KeyCode::Up),
                                VK_DOWN => Some(KeyCode::Down),
                                VK_LEFT => Some(KeyCode::Left),
                                VK_RIGHT => Some(KeyCode::Right),
                                VK_HOME => Some(KeyCode::Home),
                                VK_END => Some(KeyCode::End),
                                VK_PRIOR => Some(KeyCode::PageUp),
                                VK_NEXT => Some(KeyCode::PageDown),
                                VK_F1 => Some(KeyCode::F(1)),
                                _ if ctrl && (0x41..=0x5A).contains(&vk) => {
                                    Some(KeyCode::Char((vk as u8 + 32) as char))
                                }
                                _ if ch_u16 >= 0x20 => char::from_u32(ch_u16 as u32).map(KeyCode::Char),
                                _ => None,
                            };

                            if let Some(code) = code {
                                return Ok(Some(TermEvent::Key(KeyEvent {
                                    code,
                                    modifiers: mods,
                                })));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if std::time::Instant::now() >= deadline {
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(4));
        }
    }

    #[cfg(unix)]
    {
        let mut pfd = libc::pollfd {
            fd: libc::STDIN_FILENO,
            events: libc::POLLIN,
            revents: 0,
        };
        let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
        let rc = unsafe { libc::poll(&mut pfd, 1, ms) };
        if rc <= 0 {
            return Ok(None);
        }
        let mut buf = [0u8; 16];
        let n = unsafe { libc::read(libc::STDIN_FILENO, buf.as_mut_ptr() as *mut _, buf.len()) };
        if n <= 0 {
            return Ok(None);
        }
        let slice = &buf[..n as usize];
        if let Some(ke) = parse_unix_key(slice) {
            return Ok(Some(TermEvent::Key(ke)));
        }
        Ok(None)
    }
}

#[cfg(unix)]
fn parse_unix_key(b: &[u8]) -> Option<KeyEvent> {
    let none = KeyModifiers::default();
    let ctrl = KeyModifiers {
        ctrl: true,
        ..Default::default()
    };
    match b {
        [0x1b] => Some(KeyEvent { code: KeyCode::Esc, modifiers: none }),
        [b'\r'] | [b'\n'] => Some(KeyEvent { code: KeyCode::Enter, modifiers: none }),
        [b'\t'] => Some(KeyEvent { code: KeyCode::Tab, modifiers: none }),
        [0x7f] | [0x08] => Some(KeyEvent { code: KeyCode::Backspace, modifiers: none }),
        [0x1b, b'[', b'A'] => Some(KeyEvent { code: KeyCode::Up, modifiers: none }),
        [0x1b, b'[', b'B'] => Some(KeyEvent { code: KeyCode::Down, modifiers: none }),
        [0x1b, b'[', b'C'] => Some(KeyEvent { code: KeyCode::Right, modifiers: none }),
        [0x1b, b'[', b'D'] => Some(KeyEvent { code: KeyCode::Left, modifiers: none }),
        [0x1b, b'[', b'H'] | [0x1b, b'O', b'H'] => Some(KeyEvent { code: KeyCode::Home, modifiers: none }),
        [0x1b, b'[', b'F'] | [0x1b, b'O', b'F'] => Some(KeyEvent { code: KeyCode::End, modifiers: none }),
        [0x1b, b'[', b'3', b'~'] => Some(KeyEvent { code: KeyCode::Delete, modifiers: none }),
        [0x1b, b'[', b'5', b'~'] => Some(KeyEvent { code: KeyCode::PageUp, modifiers: none }),
        [0x1b, b'[', b'6', b'~'] => Some(KeyEvent { code: KeyCode::PageDown, modifiers: none }),
        [0x1b, b'O', b'P'] => Some(KeyEvent { code: KeyCode::F(1), modifiers: none }),
        [c] if *c >= 1 && *c <= 26 => Some(KeyEvent {
            code: KeyCode::Char((b'a' + (*c - 1)) as char),
            modifiers: ctrl,
        }),
        bytes => std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.chars().next())
            .map(|c| KeyEvent {
                code: KeyCode::Char(c),
                modifiers: none,
            }),
    }
}
