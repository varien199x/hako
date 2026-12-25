#[derive(Debug, Clone)]
pub struct Pal {
    #[allow(dead_code)]
    pub id: &'static str,
    pub name: &'static str,
    pub badge: &'static str,
    pub system_prompt: &'static str,
}

pub const BUILTIN_PALS: &[Pal] = &[
    Pal {
        id: "pocket",
        name: "Pocket Assistant",
        badge: "General",
        system_prompt: "You are Pocket, a fast, private, on-device AI assistant running locally in Rust. Be direct, accurate, and clear.",
    },
    Pal {
        id: "concise",
        name: "Pocket Brief",
        badge: "Mobile Fast",
        system_prompt: "Answer in 1 to 3 concise sentences. Prioritize signal over filler.",
    },
    Pal {
        id: "coder",
        name: "Systems Coder",
        badge: "Code",
        system_prompt: "You are a concise principal systems engineer specializing in Rust, C, Python, and debugging. Give minimal working code and root causes.",
    },
    Pal {
        id: "tutor",
        name: "Deep Tutor",
        badge: "Learn",
        system_prompt: "Explain concepts clearly from first principles using compact examples, checking intuition step by step.",
    },
    Pal {
        id: "raw",
        name: "Raw / Unconstrained",
        badge: "No Prompt",
        system_prompt: "",
    },
];
