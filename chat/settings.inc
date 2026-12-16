// ---- (1.21) Settings: OPTIONS on the chat screen ------------------------------------------------------------------
// Pages as in Garlic Imagine (ui_settings.inc draws them):
//   App            the interface's language and the dictation's (apart, as other chat apps do), the colour theme; on a
//                  PS4 Pro in Neo mode, the Pro mode on or off (neo.h)
//   Conversation   the instructions the model reads first (Garlic's, one's own, or none) and how long it may think
//   API and web    the API on / off (as L3), its key (none, or one made here), a QR code that opens the web chat
//   Report and log the log as a QR code, to photograph and send
//   Controls       what each button does
// The choices are kept in SETTINGS_FILE ("name value" lines), one's own instructions in PROMPT_FILE. Included by
// main.c.

#if defined(GARLIC_ORNITH_DUAL)
#define SETTINGS_FILE "/data/garlic_ornith_dual_settings.txt"
#define PROMPT_FILE "/data/garlic_ornith_dual_prompt.txt"
#elif defined(GARLIC_ORNITH)
#define SETTINGS_FILE "/data/garlic_ornith_settings.txt"
#define PROMPT_FILE "/data/garlic_ornith_prompt.txt"
#else
#define SETTINGS_FILE "/data/garlic_settings.txt"
#define PROMPT_FILE "/data/garlic_prompt.txt"
#endif
#define GARLIC_VERSION "1.22"

static int set_lang = -1;          // the interface's language (LANG_*), -1: the console's
static int set_asr = -1;           // the dictation's (ASR_CHOICES), -1: the interface's
static int set_theme;              // THEMES
static int32_t set_custom_rgb = -1;   // the Custom theme: its colour (-1: not made yet), saturation %, black
static int set_custom_sat = 100, set_custom_dark;
static int asr_started;            // the dictation's language when the app started (OrbisSystemParamLanguage)
static int set_exit;               // OPTIONS on a page: every page closes
static int set_neo = 1;            // a PS4 Pro: the engine in the Pro mode (neo.h), from the next start

// The colour themes, the same as Garlic Imagine's: what each one turns the blue accent into (-1: the blues as they
// are), its saturation (%), and dark: 1 the dark theme, 2 Carbon, 4 pure red accents (ui_theme_ex)
static const struct {
    StrId name;
    const char* id;   // (the web chat's name for it)
    int32_t accent;
    int sat, dark;
} THEMES[] = {
    {S_THEME_BLUE, "blue", -1, 100, 0},           {S_THEME_INDIGO, "indigo", 0x4A4FD6, 100, 0},
    {S_THEME_VIOLET, "violet", 0x7A45D8, 100, 0}, {S_THEME_PURPLE, "purple", 0xA03CC8, 100, 0},
    {S_THEME_RASPBERRY, "raspberry", 0xE8508F, 100, 0}, {S_THEME_RED, "red", 0xFF0048, 100, 4},
    {S_THEME_ORANGE, "orange", 0xE0661B, 100, 0}, {S_THEME_AMBER, "amber", 0xC77A12, 100, 0},
    {S_THEME_LIME, "lime", 0x84B81A, 100, 0},     {S_THEME_MINT, "mint", 0x2DB36A, 100, 0},
    {S_THEME_TEAL, "teal", 0x0FA08C, 100, 0},     {S_THEME_CYAN, "cyan", 0x0FA3C9, 100, 0},
    {S_THEME_GRAPHITE, "graphite", -1, 10, 0},    {S_THEME_BLACK, "black", -1, 100, 1},
    {S_THEME_CARBON, "carbon", 0xFF0048, 100, 2}, {S_THEME_CUSTOM, "custom", -1, 100, 0},
};
#define N_THEMES ((int)(sizeof(THEMES) / sizeof(THEMES[0])))
#define THEME_CUSTOM (N_THEMES - 1)
#define THEME_CARBON (N_THEMES - 2)

static const char* const LANG_NAMES[N_LANGS] = {"Español", "English", "Português", "Русский", "Français", "Deutsch",
                                                "العربية", "日本語", "简体中文", "繁體中文", "한국어"};
static const int LANG_SYS[N_LANGS] = {
    ORBIS_SYSTEM_PARAM_LANG_SPANISH, ORBIS_SYSTEM_PARAM_LANG_ENGLISH_US, ORBIS_SYSTEM_PARAM_LANG_PORTUGUESE_BR,
    ORBIS_SYSTEM_PARAM_LANG_RUSSIAN, ORBIS_SYSTEM_PARAM_LANG_FRENCH,     ORBIS_SYSTEM_PARAM_LANG_GERMAN,
    ORBIS_SYSTEM_PARAM_LANG_ARABIC,  ORBIS_SYSTEM_PARAM_LANG_JAPANESE,   ORBIS_SYSTEM_PARAM_LANG_CHINESE_S,
    ORBIS_SYSTEM_PARAM_LANG_CHINESE_T, ORBIS_SYSTEM_PARAM_LANG_KOREAN};
// The dictation's languages: Parakeet knows the European ones (it tells them apart by itself), Nemotron the others
// (asr_start). Chinese: one model for both scripts.
static const struct {
    const char* name;
    int sys;   // OrbisSystemParamLanguage
} ASR_CHOICES[] = {
    {"Español", ORBIS_SYSTEM_PARAM_LANG_SPANISH},  {"English", ORBIS_SYSTEM_PARAM_LANG_ENGLISH_US},
    {"Português", ORBIS_SYSTEM_PARAM_LANG_PORTUGUESE_BR}, {"Русский", ORBIS_SYSTEM_PARAM_LANG_RUSSIAN},
    {"Français", ORBIS_SYSTEM_PARAM_LANG_FRENCH},  {"Deutsch", ORBIS_SYSTEM_PARAM_LANG_GERMAN},
    {"Italiano", ORBIS_SYSTEM_PARAM_LANG_ITALIAN}, {"العربية", ORBIS_SYSTEM_PARAM_LANG_ARABIC},
    {"日本語", ORBIS_SYSTEM_PARAM_LANG_JAPANESE},   {"中文", ORBIS_SYSTEM_PARAM_LANG_CHINESE_S},
    {"한국어", ORBIS_SYSTEM_PARAM_LANG_KOREAN},     {"Türkçe", ORBIS_SYSTEM_PARAM_LANG_TURKISH},
    {"Tiếng Việt", ORBIS_SYSTEM_PARAM_LANG_VIETNAMESE},
};
#define N_ASR_CHOICES ((int)(sizeof(ASR_CHOICES) / sizeof(ASR_CHOICES[0])))

// The language dictation listens for: the one chosen for it, else the interface's, else the console's
static int asr_lang_code(void) {
    if (set_asr >= 0 && set_asr < N_ASR_CHOICES) return ASR_CHOICES[set_asr].sys;
    return set_lang >= 0 && set_lang < N_LANGS ? LANG_SYS[set_lang] : sys_lang;
}

static void write_file(const char* path, const char* s, size_t n) {
    int f = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (f < 0) {
        say("settings: cannot write %s", path);
        return;
    }
    write(f, s, n);
    close(f);
}

static void settings_save(void) {
    char s[256];
    int n = snprintf(s, sizeof(s), "lang %d\nasr %d\ntheme %d\ncustom %d %d %d\nprompt %d\nthink %d\nneo %d\n",
                     set_lang, set_asr, set_theme, (int)set_custom_rgb, set_custom_sat, set_custom_dark, set_prompt,
                     set_think, set_neo);
    write_file(SETTINGS_FILE, s, (size_t)n);
}

// The choices of the last session, before anything is drawn (the loading screen already has the theme). The
// interface's language: the one chosen, else the console's.
static void settings_load(void) {
    size_t n = 0;
    char* s = (char*)read_all(SETTINGS_FILE, &n);
    if (s) {
        char* t = realloc(s, n + 1);
        if (t) {
            s = t;
            s[n] = 0;
            for (char* l = s; l && *l;) {
                int a = 0, b = 0, c = 0;
                if (sscanf(l, "lang %d", &a) == 1) set_lang = a >= -1 && a < N_LANGS ? a : -1;
                else if (sscanf(l, "asr %d", &a) == 1) set_asr = a >= -1 && a < N_ASR_CHOICES ? a : -1;
                else if (sscanf(l, "theme %d", &a) == 1) set_theme = a >= 0 && a < N_THEMES ? a : 0;
                else if (sscanf(l, "custom %d %d %d", &a, &b, &c) == 3) {
                    set_custom_rgb = a >= 0 && a <= 0xFFFFFF ? a : -1;
                    set_custom_sat = b >= 0 && b <= 100 ? b : 100;
                    set_custom_dark = c != 0;
                } else if (sscanf(l, "prompt %d", &a) == 1) set_prompt = a >= 0 && a <= 2 ? a : 0;
                else if (sscanf(l, "think %d", &a) == 1) set_think = a >= 0 && a <= 2 ? a : 1;
                else if (sscanf(l, "neo %d", &a) == 1) set_neo = a != 0;
                l = strchr(l, '\n');
                if (l) l++;
            }
        }
        free(s);
    }
    char* p = (char*)read_all(PROMPT_FILE, &n);   // one's own instructions
    if (p) {
        if (n >= sizeof(own_prompt)) n = sizeof(own_prompt) - 1;
        memcpy(own_prompt, p, n);
        own_prompt[n] = 0;
        free(p);
    }
    if (set_prompt == 1 && !own_prompt[0]) set_prompt = 0;
    eng_neo_off = !set_neo;   // (engine_init reads it)
    ui_lang = set_lang >= 0 ? set_lang : lang_from_system(sys_lang);
    say("settings: interface %s (%s), dictation %d, theme %d, instructions %s (%d bytes of one's own), think %d, "
        "Pro mode %s", lang_codes[ui_lang], set_lang < 0 ? "the console's" : "chosen", asr_lang_code(), set_theme,
        set_prompt == 0 ? "Garlic's" : set_prompt == 1 ? "one's own" : "none", (int)strlen(own_prompt), set_think,
        set_neo ? "on" : "off");
}

// What GET /garlic/ui tells the web chat: the theme's colours and the interface's language
static void ui_json_update(void) {
    const char* names[24];
    uint32_t rgb[24];
    int n = ui_theme_palette(names, rgb, 24);
    char key[8], s[1536];
    int k = snprintf(s, sizeof(s), "{\"app\":\"Garlic LLM\",\"version\":\"%s\",\"key\":%s,\"lang\":\"%s\",\"theme\":\"%s\","
                     "\"colors\":{", GARLIC_VERSION, api_key(key, sizeof(key)) ? "true" : "false", lang_codes[ui_lang],
                     THEMES[set_theme].id);
    for (int i = 0; i < n && k < (int)sizeof(s) - 40; i++)
        k += snprintf(s + k, sizeof(s) - k, "%s\"%s\":\"#%06X\"", i ? "," : "", names[i], (unsigned)rgb[i]);
    snprintf(s + k, sizeof(s) - k, "}}");
    api_set_ui(s);
}

// Theme t's colours (the Custom one: the colour of one's own; not made yet, the blues)
static void theme_set(int t) {
    if (t < 0 || t >= N_THEMES) t = 0;
    if (t == THEME_CUSTOM) ui_theme_ex(set_custom_rgb, set_custom_sat / 100.0f, set_custom_dark);
    else ui_theme_ex(THEMES[t].accent, THEMES[t].sat / 100.0f, THEMES[t].dark);
    ui_json_update();
}

// What a theme's dot in the menu shows: its accent as it is (Black: black; Graphite: a grey)
static uint32_t theme_swatch(int t) {
    if (t == THEME_CUSTOM) return 0xFFFFFF;   // (a white dot with a red question mark)
    if (THEMES[t].dark & 2) return 0x161616;   // (Carbon: with a red ring)
    if (THEMES[t].dark & 1) return 0x050505;
    if (THEMES[t].dark & 4) return 0xFF1A1A;   // (Red: the pure red of its accents)
    if (THEMES[t].sat < 50) return 0x6E7178;
    return THEMES[t].accent >= 0 ? (uint32_t)THEMES[t].accent : 0x0070D1;
}

// ---- the controller on the pages: each press once; Up / Down (and Left / Right) again while held ----
typedef struct {
    uint32_t prev;
    double next, start;
} SetPad;

static void setpad_reset(SetPad* p) {
    p->prev = read_buttons();   // (a button still down from the page before is not a press here)
    p->next = p->start = 0;
}

static uint32_t setpad_read(SetPad* p) {
    uint32_t b = read_buttons(), pressed = b & ~p->prev, dirs = b & PAD_DIRS;
    double t = now();
    if (pressed & PAD_DIRS) p->start = t, p->next = t + 0.35;
    else if (dirs && t >= p->next) pressed |= dirs, p->next = t + (t - p->start > 1.2 ? 0.05 : 0.09);
    p->prev = b;
    return pressed;
}

static float toast_alpha(void) {
    double left = toast_until - now();
    return left > 0.4 ? 1.0f : left > 0 ? (float)(left / 0.4) : 0.0f;
}

// The page last drawn by page_run, to draw again under a list (page_menu)
static struct {
    const char *path, *title, *note;
    const SetRow* rows;
    int n, focus;
} last_page;

static void redraw_last_page(void) {
    draw_settings_page(last_page.path, last_page.title, last_page.rows, last_page.n, last_page.focus, last_page.note,
                       NULL, 0);
}

// A page until Cross (returns the row) or Circle / OPTIONS (-1; OPTIONS closes every page). Rows of information are
// skipped by Up / Down; *focus keeps the row in focus for the next time the page is drawn.
static int page_run(const char* path, const char* title, const SetRow* rows, int n, int* focus, const char* note) {
    SetPad pad;
    setpad_reset(&pad);
    int f = *focus < 0 || *focus >= n ? 0 : *focus;
    while (f < n - 1 && rows[f].kind == SR_INFO) f++;
    for (;;) {
        uint32_t p = setpad_read(&pad);
        if (p & ORBIS_PAD_BUTTON_UP) {
            int k = f - 1;
            while (k >= 0 && rows[k].kind == SR_INFO) k--;
            if (k >= 0) f = k;
        }
        if (p & ORBIS_PAD_BUTTON_DOWN) {
            int k = f + 1;
            while (k < n && rows[k].kind == SR_INFO) k++;
            if (k < n) f = k;
        }
        last_page.path = path, last_page.title = title, last_page.rows = rows, last_page.n = n, last_page.focus = f;
        last_page.note = note;
        if (p & (ORBIS_PAD_BUTTON_CROSS | ORBIS_PAD_BUTTON_CIRCLE | ORBIS_PAD_BUTTON_OPTIONS)) {
            *focus = f;
            if (p & ORBIS_PAD_BUTTON_OPTIONS) set_exit = 1;
            return (p & ORBIS_PAD_BUTTON_CROSS) && rows[f].kind != SR_INFO ? f : -1;
        }
        float a = toast_alpha();
        draw_settings_page(path, title, rows, n, f, note, a > 0 ? toast_text : NULL, a);
        present();
    }
}

// A list over the page last drawn, until Cross (the item) or Circle (-1)
static int page_menu(const char* title, const char* const* items, int n, int start, int chosen) {
    redraw_last_page();
    ui_backdrop_save();
    SetPad pad;
    setpad_reset(&pad);
    int f = start < 0 ? 0 : start >= n ? n - 1 : start;
    for (;;) {
        uint32_t p = setpad_read(&pad);
        if (p & ORBIS_PAD_BUTTON_UP) f = f > 0 ? f - 1 : 0;
        if (p & ORBIS_PAD_BUTTON_DOWN) f = f < n - 1 ? f + 1 : n - 1;
        if (p & (ORBIS_PAD_BUTTON_CROSS | ORBIS_PAD_BUTTON_CIRCLE)) return (p & ORBIS_PAD_BUTTON_CROSS) ? f : -1;
        draw_settings_menu(title, items, n, f, chosen);
        present();
    }
}

static const char* path2(const char* sub) {   // "Settings › <sub>"
    static char p[2][160];
    static int k;
    k ^= 1;
    snprintf(p[k], sizeof(p[k]), "%s  \xE2\x80\xBA  %s", tr(S_SETTINGS), sub);
    return p[k];
}

// ---- App: languages and theme ----

static void ui_lang_menu(void) {
    static char autoname[96];
    const char* items[1 + N_LANGS];
    snprintf(autoname, sizeof(autoname), tr(S_LANG_AUTO), LANG_NAMES[lang_from_system(sys_lang)]);
    items[0] = autoname;
    for (int i = 0; i < N_LANGS; i++) items[1 + i] = LANG_NAMES[i];
    int k = page_menu(tr(S_UI_LANG), items, 1 + N_LANGS, set_lang + 1, set_lang + 1);
    if (k < 0 || k - 1 == set_lang) return;
    set_lang = k - 1;
    ui_lang = set_lang >= 0 ? set_lang : lang_from_system(sys_lang);
    kb_ready = 0;   // (the keyboard opens in the new language)
    if (!n_msgs && !generating) pos = 0, need_close = 0;   // (an empty conversation: Garlic's instructions in it)
    settings_save();
    ui_json_update();
    say("settings: interface %s; dictation %d (started with %d)", lang_codes[ui_lang], asr_lang_code(), asr_started);
#ifndef GARLIC_27B   // (the 27B loads the dictation model at each dictation: the language is the one chosen now)
    if (asr_lang_code() != asr_started) toast(S_LANG_NEXT_START);
#endif
}

static void asr_lang_menu(void) {
    static char autoname[96];
    const char* items[1 + N_ASR_CHOICES];
    int code = set_lang >= 0 ? LANG_SYS[set_lang] : sys_lang, shown = -1;
    for (int i = 0; i < N_ASR_CHOICES; i++)
        if (ASR_CHOICES[i].sys == code) shown = i;
    snprintf(autoname, sizeof(autoname), tr(S_LANG_AUTO),
             shown >= 0 ? ASR_CHOICES[shown].name : LANG_NAMES[set_lang >= 0 ? set_lang : lang_from_system(sys_lang)]);
    items[0] = autoname;
    for (int i = 0; i < N_ASR_CHOICES; i++) items[1 + i] = ASR_CHOICES[i].name;
    int k = page_menu(tr(S_ASR_LANG), items, 1 + N_ASR_CHOICES, set_asr + 1, set_asr + 1);
    if (k < 0 || k - 1 == set_asr) return;
    set_asr = k - 1;
    settings_save();
    say("settings: dictation %d (started with %d)", asr_lang_code(), asr_started);
#ifndef GARLIC_27B   // (the 27B loads the dictation model at each dictation: the language is the one chosen now)
    if (asr_lang_code() != asr_started) toast(S_LANG_NEXT_START);
#endif
}

static int app_rows(SetRow* rows, char* lv, char* av, size_t n) {
    if (set_lang < 0) snprintf(lv, n, tr(S_LANG_AUTO), LANG_NAMES[lang_from_system(sys_lang)]);
    else snprintf(lv, n, "%s", LANG_NAMES[set_lang]);
    if (set_asr >= 0) snprintf(av, n, "%s", ASR_CHOICES[set_asr].name);
    else snprintf(av, n, tr(S_LANG_AUTO), LANG_NAMES[ui_lang]);
    rows[0] = (SetRow){tr(S_UI_LANG), NULL, lv, SR_CHOICE, 0};
    rows[1] = (SetRow){tr(S_ASR_LANG), NULL, av, SR_CHOICE, 0};
    rows[2] = (SetRow){tr(S_THEME), NULL, tr(THEMES[set_theme].name), SR_CHOICE, 0};
    if (sceKernelIsNeoMode() != 1) return 3;   // (a base PS4, or a Pro the system opened in its base mode)
    rows[3] = (SetRow){tr(S_NEO_ROW), tr(S_NEO_ROW_DESC), NULL, SR_SWITCH, set_neo};
    return 4;
}

// The Pro mode on or off. The engine sizes its buffers when it starts: it changes at the next start.
static void neo_switch(void) {
    set_neo = !set_neo;
    settings_save();
    say("settings: the Pro mode %s from the next start (the engine has it %s now)", set_neo ? "on" : "off",
        eng.neo ? "on" : "off");
    if (set_neo != eng.neo) toast(S_NEO_NEXT_START);
}

// The Custom theme's page: Red, Green and Blue (0-255) and Saturation (0-100 %) with Left / Right, faster while held;
// the black background; and the colour code typed in (#RRGGBB). Every change shows at once; Circle keeps it.
static void custom_theme_page(void) {
    enum { CR_RED, CR_GREEN, CR_BLUE, CR_SAT, CR_DARK, CR_HEX, CR_N };
    SetPad pad;
    setpad_reset(&pad);
    int f = 0, rtl = lang_rtl(ui_lang);
    int32_t shown_rgb = -2;
    int shown_sat = -1, shown_dark = -1;
    if (set_custom_rgb < 0) set_custom_rgb = 0x0070D1;
    for (;;) {
        if (set_custom_rgb != shown_rgb || set_custom_sat != shown_sat || set_custom_dark != shown_dark) {
            ui_theme_ex(set_custom_rgb, set_custom_sat / 100.0f, set_custom_dark);
            shown_rgb = set_custom_rgb, shown_sat = set_custom_sat, shown_dark = set_custom_dark;
        }
        uint32_t p = setpad_read(&pad);
        if (p & ORBIS_PAD_BUTTON_UP) f = f > 0 ? f - 1 : 0;
        if (p & ORBIS_PAD_BUTTON_DOWN) f = f < CR_N - 1 ? f + 1 : CR_N - 1;
        int dir = (p & ORBIS_PAD_BUTTON_RIGHT) ? 1 : (p & ORBIS_PAD_BUTTON_LEFT) ? -1 : 0;
        if (rtl) dir = -dir;   // (right to left, the sliders grow towards the left)
        if (dir && f <= CR_SAT) {
            double held = now() - pad.start;   // (one at a time, then 4, then 12 after two seconds held)
            int step = held < 1.0 ? 1 : held < 2.2 ? 4 : 12;
            if (f == CR_SAT) {
                int v = set_custom_sat + dir * (step == 1 ? 1 : step == 4 ? 2 : 5);
                set_custom_sat = v < 0 ? 0 : v > 100 ? 100 : v;
            } else {
                int sh = 16 - 8 * f, v = (int)(set_custom_rgb >> sh & 255) + dir * step;
                v = v < 0 ? 0 : v > 255 ? 255 : v;
                set_custom_rgb = (set_custom_rgb & ~(0xFF << sh)) | v << sh;
            }
        }
        if (f == CR_DARK && (dir || (p & ORBIS_PAD_BUTTON_CROSS))) set_custom_dark = !set_custom_dark;
        if (f == CR_HEX && (p & ORBIS_PAD_BUTTON_CROSS)) {
            char s[32];
            snprintf(s, sizeof(s), "#%06X", (unsigned)set_custom_rgb);
            draw_custom_theme((uint32_t)set_custom_rgb, set_custom_sat, set_custom_dark, f, NULL, 0);
            if (keyboard_ex(s, sizeof(s), 1, 1)) {
                const char* c = s;
                while (*c == ' ' || *c == '#') c++;
                int nd = 0;
                unsigned v = 0;
                for (; *c && nd < 7; c++, nd++) {
                    int d = *c >= '0' && *c <= '9' ? *c - '0' : *c >= 'a' && *c <= 'f' ? *c - 'a' + 10
                            : *c >= 'A' && *c <= 'F' ? *c - 'A' + 10 : -1;
                    if (d < 0) break;
                    v = v << 4 | (unsigned)d;
                }
                while (*c == ' ') c++;
                if (!*c && nd == 3) v = (v >> 8 & 15) * 0x110000 + (v >> 4 & 15) * 0x1100 + (v & 15) * 0x11, nd = 6;
                if (!*c && nd == 6) set_custom_rgb = (int32_t)v;
                else toast(S_C_BAD_HEX);
            }
            setpad_reset(&pad);
        }
        if (p & (ORBIS_PAD_BUTTON_CIRCLE | ORBIS_PAD_BUTTON_OPTIONS)) {
            if (p & ORBIS_PAD_BUTTON_OPTIONS) set_exit = 1;
            break;
        }
        float a = toast_alpha();
        draw_custom_theme((uint32_t)set_custom_rgb, set_custom_sat, set_custom_dark, f, a > 0 ? toast_text : NULL, a);
        present();
    }
    set_theme = THEME_CUSTOM;
    theme_set(set_theme);
    settings_save();
    say("settings: custom theme #%06X, saturation %d %%, black %d", (unsigned)set_custom_rgb, set_custom_sat,
        set_custom_dark);
}

// The themes over the App page, in two columns with a dot of each one's colour; the page takes each one's colours as
// the focus moves (Circle: back to the one there was). Cross on Custom opens its page.
static void theme_menu(void) {
    const char* items[N_THEMES];
    uint32_t dots[N_THEMES];
    for (int i = 0; i < N_THEMES; i++) items[i] = tr(THEMES[i].name), dots[i] = theme_swatch(i);
    int was = set_theme, f = was, shown = -1, rtl = lang_rtl(ui_lang);
    if (set_custom_rgb < 0) {   // the colour of one's own starts from the theme there was
        set_custom_rgb = (int32_t)(THEMES[was].accent >= 0 ? THEMES[was].accent : 0x0070D1);
        set_custom_sat = THEMES[was].sat, set_custom_dark = (THEMES[was].dark & 3) != 0;
    }
    SetPad pad;
    setpad_reset(&pad);
    for (;;) {
        if (f != shown) {
            set_theme = f;
            theme_set(f);
            redraw_last_page();   // (the page behind the list, in this theme)
            ui_backdrop_save();
            shown = f;
        }
        uint32_t p = setpad_read(&pad);
        int col = f % 2, left = rtl ? ORBIS_PAD_BUTTON_RIGHT : ORBIS_PAD_BUTTON_LEFT;
        if (p & ORBIS_PAD_BUTTON_UP) f = f >= 2 ? f - 2 : f;
        if (p & ORBIS_PAD_BUTTON_DOWN) f = f + 2 < N_THEMES ? f + 2 : f;
        if ((p & left) && col == 1) f--;
        if ((p & (ORBIS_PAD_BUTTON_LEFT | ORBIS_PAD_BUTTON_RIGHT) & ~left) && col == 0 && f + 1 < N_THEMES) f++;
        if ((p & ORBIS_PAD_BUTTON_CROSS) && f == THEME_CUSTOM) {
            custom_theme_page();
            return;
        }
        if (p & (ORBIS_PAD_BUTTON_CROSS | ORBIS_PAD_BUTTON_CIRCLE)) {
            if (p & ORBIS_PAD_BUTTON_CIRCLE) f = was;
            break;
        }
        draw_theme_menu(tr(S_THEME), items, dots, N_THEMES, f, was, THEME_CUSTOM, THEME_CARBON);
        present();
    }
    set_theme = f;
    theme_set(f);
    settings_save();
    say("settings: theme %s", THEMES[set_theme].id);
}

static void app_page(void) {
    int focus = 0;
    while (!set_exit) {
        SetRow rows[4];
        char lv[96], av[96];
        int n = app_rows(rows, lv, av, sizeof(lv));
        int k = page_run(tr(S_SETTINGS), tr(S_OPT_APP), rows, n, &focus, NULL);
        if (k < 0) return;
        if (k == 0) ui_lang_menu();
        else if (k == 1) asr_lang_menu();
        else if (k == 2) theme_menu();
        else neo_switch();
    }
}

// ---- Conversation: the instructions and how long it thinks ----

// The instructions changed: an empty conversation starts again with them; one under way keeps the old ones until a
// new conversation (Triangle)
static void prompt_changed(void) {
    settings_save();
    if (!n_msgs && !generating) pos = 0, need_close = 0;
    say("settings: instructions %s (%d bytes)", set_prompt == 0 ? "Garlic's" : set_prompt == 1 ? "one's own" : "none",
        set_prompt == 1 ? (int)strlen(own_prompt) : 0);
}

static void prompt_page(void) {
    int focus = 0;
    while (!set_exit) {
        static char note[sizeof(own_prompt) + 400];
        const char* text = set_prompt == 1 ? own_prompt : tr(S_SYSTEM_PROMPT);
        if (set_prompt == 2) snprintf(note, sizeof(note), "%s\n\n%s", tr(S_PROMPT_OFF_NOTE), tr(S_PROMPT_NEXT));
        else snprintf(note, sizeof(note), "\xE2\x80\x9C%s\xE2\x80\x9D\n\n%s", text, tr(S_PROMPT_NEXT));
        SetRow rows[] = {{tr(S_PROMPT_USE), NULL, NULL, SR_SWITCH, set_prompt != 2},
                         {tr(S_EDIT), NULL, NULL, SR_ACTION, 0},
                         {tr(S_PROMPT_RESET), NULL, NULL, SR_ACTION, 0}};
        int k = page_run(path2(tr(S_OPT_CHAT)), tr(S_PROMPT_ROW), rows, 3, &focus, note);
        if (k < 0) return;
        if (k == 0) {   // on: one's own if there are any, else Garlic's
            set_prompt = set_prompt == 2 ? (own_prompt[0] ? 1 : 0) : 2;
            prompt_changed();
        } else if (k == 1) {   // edit: what is in use now, on the keyboard
            static char buf[sizeof(own_prompt)];
            snprintf(buf, sizeof(buf), "%s", set_prompt == 1 ? own_prompt : set_prompt == 0 ? tr(S_SYSTEM_PROMPT) : "");
            redraw_last_page();
            if (keyboard_ex(buf, sizeof(buf) - 8, 1, 1)) {
                snprintf(own_prompt, sizeof(own_prompt), "%s", buf);
                write_file(PROMPT_FILE, own_prompt, strlen(own_prompt));
                set_prompt = strcmp(own_prompt, tr(S_SYSTEM_PROMPT)) ? 1 : 0;
                prompt_changed();
            }
        } else {   // Garlic's again (one's own are kept in PROMPT_FILE, but no longer used)
            set_prompt = 0;
            prompt_changed();
            toast(S_PROMPT_RESTORED);
        }
    }
}

static void think_menu(void) {
    static char names[3][64];
    const char* items[3];
    const StrId w[3] = {S_THINK_SHORT, S_THINK_NORMAL, S_THINK_LONG};
    for (int i = 0; i < 3; i++) snprintf(names[i], sizeof(names[i]), "%s · %d", tr(w[i]), THINK_CAPS[i]), items[i] = names[i];
    int k = page_menu(tr(S_THINK_LEN), items, 3, set_think, set_think);
    if (k < 0 || k == set_think) return;
    set_think = k;
    think_cap = THINK_CAPS[k];
    settings_save();
    say("settings: think up to %d tokens", think_cap);
}

static void chat_page(void) {
    int focus = 0;
    while (!set_exit) {
        static char tv[64];
        const StrId w[3] = {S_THINK_SHORT, S_THINK_NORMAL, S_THINK_LONG};
        snprintf(tv, sizeof(tv), "%s · %d", tr(w[set_think]), think_cap);
        StrId pv = set_prompt == 0 ? S_PROMPT_GARLIC : set_prompt == 1 ? S_PROMPT_OWN : S_PROMPT_NONE;
        SetRow rows[] = {{tr(S_PROMPT_ROW), tr(S_PROMPT_ROW_DESC), tr(pv), SR_PAGE, 0},
                         {tr(S_THINK_LEN), tr(S_THINK_LEN_DESC), tv, SR_CHOICE, 0}};
        int k = page_run(tr(S_SETTINGS), tr(S_OPT_CHAT), rows, 2, &focus, NULL);
        if (k < 0) return;
        if (k == 0) prompt_page();
        else think_menu();
    }
}

// ---- API and web chat ----

// Whether the API is on when the app opens (API_FILE: "1"); L3 turns it on and off for now
static int api_autostart(void) {
    size_t sz = 0;
    char* f = (char*)read_all(API_FILE, &sz);
    int on = f && sz && f[0] == '1';
    free(f);
    return on;
}

// Random bytes for a key: the system's generator when the sandbox lets the app read it, mixed with the clock's
static void random_bytes(uint8_t* b, int n) {
    int f = open("/dev/urandom", O_RDONLY), got = 0;
    if (f >= 0) {
        got = read(f, b, n) == n;
        close(f);
    }
    if (!got) memset(b, 0, n);
    uint64_t x = sceKernelReadTsc() ^ ((uint64_t)sceKernelGetProcessTime() << 21) ^ (uint64_t)(uintptr_t)b;
    for (int i = 0; i < n; i++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;   // (xorshift64)
        x += sceKernelReadTsc();
        b[i] ^= (uint8_t)(x >> 24);
    }
}

// A new key: "gk-" and four groups of four letters and digits that cannot be mistaken for each other (80 bits)
static void make_key(char* out) {
    static const char A[] = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    uint8_t r[16];
    random_bytes(r, 16);
    int k = sprintf(out, "gk");
    for (int i = 0; i < 16; i++) {
        if (i % 4 == 0) out[k++] = '-';
        out[k++] = A[r[i] & 31];
    }
    out[k] = 0;
}

// The QR code a phone scans: the web chat, with the key after # (the browser keeps it; it is not sent in the request)
static void api_qr_page(void) {
    static uint8_t qr[REPORT_QR_BYTES];
    char key[256], url[400], l0[300], l2[300], l3[320];
    int has = api_key(key, sizeof(key));
    if (has) snprintf(url, sizeof(url), "http://%s/#k=%s", api_address(), key);
    else snprintf(url, sizeof(url), "http://%s/", api_address());
    int size = text_qr(url, qr);
    snprintf(l0, sizeof(l0), "http://%s", api_address());
    snprintf(l2, sizeof(l2), "http://%s/v1", api_address());
    if (has) snprintf(l3, sizeof(l3), "%s: %s", tr(S_API_KEY), key);
    else snprintf(l3, sizeof(l3), "%s", tr(S_API_NO_KEY));
    const char* lines[] = {l0, tr(S_QR_APPS), l2, l3};
    say("settings: QR code of the web chat (%d modules)", size);
    SetPad pad;
    setpad_reset(&pad);
    for (;;) {
        uint32_t p = setpad_read(&pad);
        if (p & (ORBIS_PAD_BUTTON_CIRCLE | ORBIS_PAD_BUTTON_CROSS | ORBIS_PAD_BUTTON_OPTIONS)) {
            if (p & ORBIS_PAD_BUTTON_OPTIONS) set_exit = 1;
            return;
        }
        draw_qr_page(path2(tr(S_OPT_API)), tr(S_QR_TITLE), qr, size > 0 ? size : 0, qr_module, lines, 4, tr(S_QR_SCAN));
        present();
    }
}

static void api_page(void) {
    int focus = 0;
    while (!set_exit) {
        char key[256], addr[64];
        int on = api_enabled(), has = api_key(key, sizeof(key));
        snprintf(addr, sizeof(addr), "http://%s", api_address());
        SetRow rows[6];
        int n = 0, r_addr = -1, r_key = -1, r_new = -1, r_qr = -1;
        int start = api_autostart();
        rows[n++] = (SetRow){tr(S_API_AUTOSTART), tr(on ? S_API_NOW_ON : S_API_NOW_OFF), NULL, SR_SWITCH, start};
        if (on) r_addr = n, rows[n++] = (SetRow){tr(S_API_ADDRESS), NULL, addr, SR_INFO, 0};
        int r_ks = n;
        rows[n++] = (SetRow){tr(S_API_KEY_SWITCH), tr(S_API_KEY_DESC), NULL, SR_SWITCH, has};
        if (has) {
            r_key = n, rows[n++] = (SetRow){tr(S_API_KEY), NULL, key, SR_INFO, 0};
            r_new = n, rows[n++] = (SetRow){tr(S_API_NEW_KEY), tr(S_API_NEW_KEY_DESC), NULL, SR_ACTION, 0};
        }
        r_qr = n, rows[n++] = (SetRow){tr(S_API_QR_ROW), tr(S_API_QR_DESC), NULL, SR_ACTION, 0};
        (void)r_addr, (void)r_key;
        int k = page_run(tr(S_SETTINGS), tr(S_OPT_API), rows, n, &focus, on ? NULL : tr(S_API_L3_HINT));
        if (k < 0) return;
        if (k == 0) {   // on when Garlic opens, or not (now it stays as it is: L3)
            write_file(API_FILE, start ? "0" : "1", 1);
            say("settings: the API %s when the app opens", start ? "stays off" : "is on");
        }
        else if (k == r_ks || k == r_new) {   // a key (a new one), or none
            if (k == r_ks && has) {
                api_set_key(NULL);
            } else {
                char nk[32];
                make_key(nk);
                api_set_key(nk);
                toast(S_API_KEY_MADE);
            }
            ui_json_update();
            // (the rows change: the focus stays on the row that was pressed)
        } else if (k == r_qr) {
            if (!on) toast(S_API_L3_HINT);
            else api_qr_page();
        }
    }
}

// ---- Report and log ----

// The log's first REPORT_HEAD bytes and its last 60 KiB (far more than a QR code holds), whatever its size: a long
// log is not read whole into the little system memory left. *whole: the file's size.
static char* log_ends(const char* path, size_t* n, size_t* whole) {
    enum { TAIL = 60 << 10 };
    int f = open(path, O_RDONLY);
    if (f < 0) return NULL;
    off_t size = lseek(f, 0, SEEK_END);
    if (size < 0) size = 0;
    int cut = size > REPORT_HEAD + TAIL;
    size_t head = cut ? REPORT_HEAD : (size_t)size, tail = cut ? TAIL : 0;
    char* buf = malloc(head + tail + 1);
    int ok = buf && pread(f, buf, head, 0) == (ssize_t)head &&
             (!tail || pread(f, buf + head, tail, size - (off_t)tail) == (ssize_t)tail);
    close(f);
    if (!ok) {
        free(buf);
        return NULL;
    }
    buf[head + tail] = 0;
    *n = head + tail, *whole = (size_t)size;
    return buf;
}

static void report_page_log(const char* path, const char* title) {
    static uint8_t qr[REPORT_QR_BYTES];
    size_t n = 0, whole = 0;
    char* log = log_ends(path, &n, &whole);
    int size = log ? report_qr(log, n, whole, qr) : -1;
    free(log);
    char l0[200], l1[200];
    size_t flex = 0;
    ((int32_t(*)(size_t*))sceKernelAvailableFlexibleMemorySize)(&flex);
    snprintf(l0, sizeof(l0), "Garlic LLM %s · %s · %s", GARLIC_VERSION,
             sceKernelIsNeoMode() != 1 ? "PS4" : eng.neo ? "PS4 Pro" : "PS4 Pro (Pro mode off)", MODEL_SHOWN);
    snprintf(l1, sizeof(l1), "%u KB · %u MiB", (unsigned)(whole >> 10), (unsigned)(flex >> 20));
    const char* lines[] = {l0, l1};
    say("settings: report of %s, %u bytes (%u read), QR code %d modules", path, (unsigned)whole, (unsigned)n, size);
    SetPad pad;
    setpad_reset(&pad);
    for (;;) {
        uint32_t p = setpad_read(&pad);
        if (p & (ORBIS_PAD_BUTTON_CIRCLE | ORBIS_PAD_BUTTON_CROSS | ORBIS_PAD_BUTTON_OPTIONS)) {
            if (p & ORBIS_PAD_BUTTON_OPTIONS) set_exit = 1;
            return;
        }
        draw_qr_page(path2(tr(S_OPT_REPORT)), title, qr, size > 0 ? size : 0, qr_module, lines, 2, tr(S_REPORT_HINT));
        present();
    }
}

static void report_page(void) {
    int focus = 0;
    while (!set_exit) {
        SetRow rows[] = {{tr(S_LOG_NOW), NULL, NULL, SR_PAGE, 0}, {tr(S_LOG_PREV), tr(S_LOG_PREV_DESC), NULL, SR_PAGE, 0}};
        int k = page_run(tr(S_SETTINGS), tr(S_OPT_REPORT), rows, 2, &focus, NULL);
        if (k < 0) return;
        if (k == 0) report_page_log(LOG_FILE, tr(S_REPORT_TITLE));
        else report_page_log(LOG_PREV, tr(S_LOG_PREV));
    }
}

static void help_page(void) {
    SetPad pad;
    setpad_reset(&pad);
    for (;;) {
        uint32_t p = setpad_read(&pad);
        if (p & (ORBIS_PAD_BUTTON_CIRCLE | ORBIS_PAD_BUTTON_CROSS | ORBIS_PAD_BUTTON_OPTIONS)) {
            if (p & ORBIS_PAD_BUTTON_OPTIONS) set_exit = 1;
            return;
        }
        draw_help();
        present();
    }
}

// OPTIONS on the chat screen. The model waits meanwhile (an API request too, as while one types).
static void settings_run(void) {
    say("settings: open");
    int focus = 0;
    set_exit = 0;
    while (!set_exit) {
        SetRow rows[6];
        int n = 0;
        if (dual)   // (the package with both models: which one runs; the app restarts with the other)
            rows[n++] = (SetRow){tr(S_DUAL_ROW), tr(S_DUAL_ROW_DESC), DUAL_SELF_NAME, SR_CHOICE, 0};
        rows[n++] = (SetRow){tr(S_OPT_APP), tr(S_OPT_APP_DESC), NULL, SR_PAGE, 0};
        rows[n++] = (SetRow){tr(S_OPT_CHAT), tr(S_OPT_CHAT_DESC), NULL, SR_PAGE, 0};
        rows[n++] = (SetRow){tr(S_OPT_API), tr(S_OPT_API_DESC), NULL, SR_PAGE, 0};
        rows[n++] = (SetRow){tr(S_OPT_REPORT), tr(S_OPT_REPORT_DESC), NULL, SR_PAGE, 0};
        rows[n++] = (SetRow){tr(S_OPT_HELP), tr(S_OPT_HELP_DESC), NULL, SR_PAGE, 0};
        int k = page_run(NULL, tr(S_SETTINGS), rows, n, &focus, NULL);
        if (k < 0) break;
        if (dual) k--;   // (the model's row came first: -1)
        if (k < 0) dual_menu();
        else if (k == 0) app_page();
        else if (k == 1) chat_page();
        else if (k == 2) api_page();
        else if (k == 3) report_page();
        else help_page();
    }
    set_exit = 0;
    say("settings: closed");
}
