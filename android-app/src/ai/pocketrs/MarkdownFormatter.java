package ai.pocketrs;

import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.net.Uri;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.TextPaint;
import android.text.method.LinkMovementMethod;
import android.text.style.BackgroundColorSpan;
import android.text.style.ClickableSpan;
import android.text.style.ForegroundColorSpan;
import android.text.style.MetricAffectingSpan;
import android.text.style.StyleSpan;
import android.text.style.UnderlineSpan;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Hako · Sumi x Sigil Markdown renderer matching Screens 01, 04, and 05:
 * - Borderless assistant prose (`Instrument Sans 15.5sp`, 24dp line height)
 * - Collapsible 32dp `<think>` row (`› Thought for 1.8 s`), expanded in cut-10 well (`ink2`)
 * - 5dp diamond bullet lists (`ink3`), numbered lists, **bold** (600), *italic*, `inline code`
 * - Clickable `live` (#9DB4E0) underlined links
 * - Horizontally scrollable plain tables inside cut-10 well (`IBM Plex Mono 12sp`, 1dp `line`)
 * - Cut-10 code cards with 44dp header + Copy button + exact Sumi syntax (white keyword,
 *   IBM Plex Mono Italic comments in `ink3`, `warn` numbers, `ink` plain)
 */
public final class MarkdownFormatter {
    private static final Pattern CODE_TOKEN = Pattern.compile(
        "(//[^\\n]*|#[^\\n]*|\"\"\"[\\s\\S]*?\"\"\"|'''[\\s\\S]*?'''|\"(?:\\\\.|[^\"\\\\])*\"|'(?:\\\\.|[^'\\\\])*'|\\b\\d+(?:\\.\\d+)?\\b|\\b[A-Za-z_][A-Za-z0-9_]*\\b)"
    );
    private static final Pattern NUMBERED_LIST = Pattern.compile("^(\\s*)(\\d+)\\.\\s+(.*)$");
    private static final Pattern BULLET_LIST = Pattern.compile("^(\\s*)[-*•]\\s+(.*)$");
    private static final Pattern HEADING_LINE = Pattern.compile("^(#{1,4})\\s+(.*)$");
    private static final Pattern TABLE_SEP = Pattern.compile("^\\|?\\s*:?-{2,}:?\\s*(\\|\\s*:?-{2,}:?\\s*)+\\|?$");

    private static final Set<String> KEYWORDS = new HashSet<>();
    static {
        String[] kws = {
            "def", "return", "if", "elif", "else", "for", "while", "in", "import", "from", "as",
            "class", "try", "except", "with", "lambda", "pass", "break", "continue", "None", "True", "False",
            "fn", "let", "mut", "pub", "struct", "enum", "impl", "match", "use", "mod", "const", "unsafe",
            "async", "await", "function", "var", "new", "this", "public", "private", "static", "final", "void",
            "int", "float", "double", "boolean", "char", "auto", "bool", "sizeof", "typedef"
        };
        for (String k : kws) KEYWORDS.add(k);
    }

    private MarkdownFormatter() {}

    private static int dpx(Context ctx, float v) {
        return TelemetryViews.dpx(ctx, v);
    }

    /** Custom Typeface span so inline code & syntax tokens use our bundled IBM Plex Mono TTFs. */
    private static final class CustomTypefaceSpan extends MetricAffectingSpan {
        private final Typeface tf;
        CustomTypefaceSpan(Typeface tf) { this.tf = tf; }
        @Override public void updateDrawState(TextPaint ds) { apply(ds); }
        @Override public void updateMeasureState(TextPaint p) { apply(p); }
        private void apply(Paint p) { p.setTypeface(tf); }
    }

    public static void renderInto(
        Context ctx,
        LinearLayout container,
        String raw,
        double thinkSec,
        boolean streaming,
        boolean[] thinkExpanded
    ) {
        container.removeAllViews();
        if (raw == null || raw.isEmpty()) {
            TextView tv = makeProseView(ctx, streaming ? "…" : "(empty response)", false);
            tv.setTextColor(TelemetryViews.INK3);
            container.addView(tv);
            return;
        }

        String thought = null;
        boolean thinkClosed = false;
        String body = raw;

        int tStart = raw.indexOf("<think>");
        if (tStart >= 0) {
            int tEnd = raw.indexOf("</think>", tStart + 7);
            String before = raw.substring(0, tStart).trim();
            if (tEnd >= 0) {
                thought = raw.substring(tStart + 7, tEnd).trim();
                thinkClosed = true;
                String after = raw.substring(tEnd + 8).trim();
                body = before.isEmpty() ? after : (before + "\n\n" + after);
            } else {
                thought = raw.substring(tStart + 7).trim();
                thinkClosed = false;
                body = before;
            }
        }

        if (thought != null && (!thought.isEmpty() || !thinkClosed)) {
            container.addView(buildThinkDrawer(ctx, thought, thinkSec, thinkClosed, thinkExpanded));
        }

        if (body.isEmpty()) return;

        int pos = 0;
        int len = body.length();
        while (pos < len) {
            int fenceStart = body.indexOf("```", pos);
            if (fenceStart < 0) {
                renderProseBlocks(ctx, container, body.substring(pos));
                break;
            }
            if (fenceStart > pos) {
                renderProseBlocks(ctx, container, body.substring(pos, fenceStart));
            }
            int nl = body.indexOf('\n', fenceStart + 3);
            String lang;
            int codeStart;
            if (nl >= 0) {
                lang = body.substring(fenceStart + 3, nl).trim();
                codeStart = nl + 1;
            } else {
                lang = body.substring(fenceStart + 3).trim();
                codeStart = len;
            }
            int fenceEnd = body.indexOf("```", codeStart);
            String code;
            if (fenceEnd >= 0) {
                code = body.substring(codeStart, fenceEnd);
                pos = fenceEnd + 3;
                if (pos < len && body.charAt(pos) == '\r') pos++;
                if (pos < len && body.charAt(pos) == '\n') pos++;
            } else {
                code = body.substring(codeStart);
                pos = len;
            }
            if (code.endsWith("\n")) code = code.substring(0, code.length() - 1);
            container.addView(buildCodeCard(ctx, lang, code));
        }
    }

    private static View buildThinkDrawer(
        Context ctx,
        String thought,
        double thinkSec,
        boolean closed,
        boolean[] expandedState
    ) {
        LinearLayout wrap = new LinearLayout(ctx);
        wrap.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams wlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        wlp.bottomMargin = dpx(ctx, 10);
        wrap.setLayoutParams(wlp);

        TextView row = new TextView(ctx);
        row.setMinHeight(dpx(ctx, 32));
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setTextColor(closed ? TelemetryViews.INK3 : TelemetryViews.INK2);
        row.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        row.setTypeface(HakoFonts.mono(ctx));
        row.setFocusable(true);

        TextView body = new TextView(ctx);
        body.setText(thought.isEmpty() ? "…" : thought);
        body.setTextColor(TelemetryViews.INK2);
        body.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        body.setTypeface(HakoFonts.sans(ctx));
        body.setLineSpacing(TelemetryViews.dp(ctx, 4f), 1.0f);
        body.setBackground(TelemetryViews.cut(ctx, TelemetryViews.CUT_CARD, TelemetryViews.WELL, 0));
        body.setPadding(dpx(ctx, 14), dpx(ctx, 12), dpx(ctx, 14), dpx(ctx, 12));
        LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        blp.topMargin = dpx(ctx, 4);

        Runnable sync = () -> {
            // Show the reasoning trace live while actively thinking, then collapse cleanly once `</think>` arrives
            // (unless the user explicitly toggled it open).
            boolean open = !closed || expandedState[0];
            String chev = open ? "⌄" : "›";
            if (!closed) {
                row.setText(chev + "  Thinking…");
            } else if (thinkSec >= 0.05) {
                row.setText(String.format(Locale.US, "%s  Thought for %.1f s", chev, thinkSec));
            } else {
                row.setText(chev + "  Thought");
            }
            body.setVisibility(open ? View.VISIBLE : View.GONE);
        };
        sync.run();
        row.setOnClickListener(v -> {
            expandedState[0] = !expandedState[0];
            sync.run();
        });

        wrap.addView(row);
        wrap.addView(body, blp);
        return wrap;
    }

    private static View buildCodeCard(Context ctx, String lang, String code) {
        LinearLayout card = new LinearLayout(ctx);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(TelemetryViews.cut(ctx, TelemetryViews.CUT_CARD, TelemetryViews.WELL, 0));
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        clp.topMargin = dpx(ctx, 4);
        clp.bottomMargin = dpx(ctx, 12);
        card.setLayoutParams(clp);

        // 44dp header: mono 11.5 language left, Copy button right
        LinearLayout hdr = new LinearLayout(ctx);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        hdr.setMinimumHeight(dpx(ctx, 44));
        hdr.setPadding(dpx(ctx, 16), dpx(ctx, 6), dpx(ctx, 12), dpx(ctx, 6));

        TextView langTv = new TextView(ctx);
        langTv.setText((lang == null || lang.isEmpty()) ? "text" : lang.toLowerCase(Locale.US));
        langTv.setTextColor(TelemetryViews.INK3);
        langTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        langTv.setTypeface(HakoFonts.mono(ctx));
        hdr.addView(langTv, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView copyBtn = new TextView(ctx);
        copyBtn.setText("Copy");
        copyBtn.setTextColor(TelemetryViews.INK2);
        copyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        copyBtn.setTypeface(HakoFonts.mono(ctx));
        copyBtn.setMinHeight(dpx(ctx, 36));
        copyBtn.setGravity(Gravity.CENTER);
        copyBtn.setBackground(TelemetryViews.interactiveCut(
            ctx, TelemetryViews.CUT_CHIP, 0, TelemetryViews.LINE, 0, 0
        ));
        copyBtn.setPadding(dpx(ctx, 10), dpx(ctx, 6), dpx(ctx, 10), dpx(ctx, 6));
        copyBtn.setFocusable(true);
        copyBtn.setOnClickListener(v -> {
            ClipboardManager cm = (ClipboardManager) ctx.getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("hako_code", code));
                copyBtn.setText("Copied");
                copyBtn.setTextColor(TelemetryViews.LIVE);
                Toast.makeText(ctx, "Copied", Toast.LENGTH_SHORT).show();
                copyBtn.postDelayed(() -> {
                    copyBtn.setText("Copy");
                    copyBtn.setTextColor(TelemetryViews.INK2);
                }, 1400);
            }
        });
        hdr.addView(copyBtn);
        card.addView(hdr);

        View div = new View(ctx);
        div.setBackgroundColor(TelemetryViews.LINE);
        card.addView(div, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, Math.max(1, dpx(ctx, 1))));

        // Code body (mono 12 / 19, wraps cleanly per ANATOMY.md)
        TextView codeTv = new TextView(ctx);
        codeTv.setText(highlightCode(ctx, code));
        codeTv.setTextColor(TelemetryViews.INK);
        codeTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        codeTv.setTypeface(HakoFonts.mono(ctx));
        codeTv.setLineSpacing(TelemetryViews.dp(ctx, 4.5f), 1.0f);
        codeTv.setPadding(dpx(ctx, 16), dpx(ctx, 14), dpx(ctx, 16), dpx(ctx, 16));
        codeTv.setTextIsSelectable(true);
        card.addView(codeTv);

        return card;
    }

    private static void renderProseBlocks(Context ctx, LinearLayout container, String raw) {
        String[] lines = raw.replace("\r\n", "\n").split("\n", -1);
        StringBuilder para = new StringBuilder();
        int i = 0;
        while (i < lines.length) {
            String line = lines[i];
            String trimmed = line.trim();

            if (trimmed.isEmpty()) {
                flushParagraph(ctx, container, para);
                i++;
                continue;
            }

            // Markdown table
            if (trimmed.contains("|") && i + 1 < lines.length && TABLE_SEP.matcher(lines[i + 1].trim()).matches()) {
                flushParagraph(ctx, container, para);
                List<String[]> rows = new ArrayList<>();
                rows.add(splitTableRow(trimmed));
                i += 2;
                while (i < lines.length && lines[i].trim().contains("|") && !lines[i].trim().isEmpty()) {
                    rows.add(splitTableRow(lines[i].trim()));
                    i++;
                }
                container.addView(buildTableCard(ctx, rows));
                continue;
            }

            Matcher hm = HEADING_LINE.matcher(trimmed);
            if (hm.matches()) {
                flushParagraph(ctx, container, para);
                int level = hm.group(1).length();
                TextView h = new TextView(ctx);
                h.setText(formatInline(ctx, hm.group(2)));
                h.setTextColor(TelemetryViews.INK);
                h.setTextSize(TypedValue.COMPLEX_UNIT_SP, level <= 2 ? 18f : 16f);
                h.setTypeface(HakoFonts.sansSemiBold(ctx));
                LinearLayout.LayoutParams hlp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                hlp.topMargin = dpx(ctx, 8);
                hlp.bottomMargin = dpx(ctx, 6);
                container.addView(h, hlp);
                i++;
                continue;
            }

            Matcher bm = BULLET_LIST.matcher(line);
            if (bm.matches()) {
                flushParagraph(ctx, container, para);
                int depth = Math.min(3, bm.group(1).length() / 2);
                container.addView(buildDiamondListRow(ctx, bm.group(2), depth));
                i++;
                continue;
            }

            Matcher nm = NUMBERED_LIST.matcher(line);
            if (nm.matches()) {
                flushParagraph(ctx, container, para);
                int depth = Math.min(3, nm.group(1).length() / 2);
                container.addView(buildNumberListRow(ctx, nm.group(2) + ".", nm.group(3), depth));
                i++;
                continue;
            }

            if (para.length() > 0) para.append('\n');
            para.append(line);
            i++;
        }
        flushParagraph(ctx, container, para);
    }

    private static void flushParagraph(Context ctx, LinearLayout container, StringBuilder para) {
        String s = para.toString().trim();
        para.setLength(0);
        if (s.isEmpty()) return;
        SpannableStringBuilder formatted = formatInline(ctx, s);
        boolean hasLink = formatted.getSpans(0, formatted.length(), ClickableSpan.class).length > 0;
        TextView tv = makeProseView(ctx, formatted, hasLink);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dpx(ctx, 10);
        container.addView(tv, lp);
    }

    /** 5dp diamond bullet in `ink3`, 10dp gap, 10dp between items (ANATOMY.md). */
    private static View buildDiamondListRow(Context ctx, String content, int depth) {
        LinearLayout row = new LinearLayout(ctx);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.TOP);
        LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rlp.leftMargin = dpx(ctx, depth * 14);
        rlp.bottomMargin = dpx(ctx, 10);
        row.setLayoutParams(rlp);

        TelemetryViews.DiamondView diamond = new TelemetryViews.DiamondView(ctx, TelemetryViews.INK3);
        LinearLayout.LayoutParams dlp = new LinearLayout.LayoutParams(dpx(ctx, 5), dpx(ctx, 5));
        dlp.topMargin = dpx(ctx, 9);
        dlp.rightMargin = dpx(ctx, 10);
        row.addView(diamond, dlp);

        SpannableStringBuilder formatted = formatInline(ctx, content);
        boolean hasLink = formatted.getSpans(0, formatted.length(), ClickableSpan.class).length > 0;
        row.addView(makeProseView(ctx, formatted, hasLink), new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        return row;
    }

    private static View buildNumberListRow(Context ctx, String num, String content, int depth) {
        LinearLayout row = new LinearLayout(ctx);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.TOP);
        LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rlp.leftMargin = dpx(ctx, depth * 14);
        rlp.bottomMargin = dpx(ctx, 10);
        row.setLayoutParams(rlp);

        TextView m = new TextView(ctx);
        m.setText(num);
        m.setTextColor(TelemetryViews.INK3);
        m.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        m.setTypeface(HakoFonts.monoMedium(ctx));
        m.setMinWidth(dpx(ctx, 20));
        LinearLayout.LayoutParams mlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        mlp.topMargin = dpx(ctx, 2);
        mlp.rightMargin = dpx(ctx, 8);
        row.addView(m, mlp);

        SpannableStringBuilder formatted = formatInline(ctx, content);
        boolean hasLink = formatted.getSpans(0, formatted.length(), ClickableSpan.class).length > 0;
        row.addView(makeProseView(ctx, formatted, hasLink), new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        return row;
    }

    private static String[] splitTableRow(String line) {
        String s = line;
        if (s.startsWith("|")) s = s.substring(1);
        if (s.endsWith("|")) s = s.substring(0, s.length() - 1);
        String[] parts = s.split("\\|", -1);
        for (int i = 0; i < parts.length; i++) parts[i] = parts[i].trim();
        return parts;
    }

    /** Plain table inside cut-10 well, mono 12/18, header `ink3`, 1dp `line` under each row. */
    private static View buildTableCard(Context ctx, List<String[]> rows) {
        int cols = 0;
        for (String[] r : rows) cols = Math.max(cols, r.length);
        if (cols == 0) return new View(ctx);

        LinearLayout outer = new LinearLayout(ctx);
        outer.setOrientation(LinearLayout.VERTICAL);
        outer.setBackground(TelemetryViews.cut(ctx, TelemetryViews.CUT_CARD, TelemetryViews.WELL, 0));
        outer.setPadding(dpx(ctx, 14), dpx(ctx, 10), dpx(ctx, 14), dpx(ctx, 10));
        LinearLayout.LayoutParams olp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        olp.topMargin = dpx(ctx, 4);
        olp.bottomMargin = dpx(ctx, 12);
        outer.setLayoutParams(olp);

        HorizontalScrollView hsv = new HorizontalScrollView(ctx);
        hsv.setHorizontalScrollBarEnabled(true);
        LinearLayout grid = new LinearLayout(ctx);
        grid.setOrientation(LinearLayout.VERTICAL);

        for (int r = 0; r < rows.size(); r++) {
            String[] cells = rows.get(r);
            boolean isHeader = (r == 0);
            LinearLayout tr = new LinearLayout(ctx);
            tr.setOrientation(LinearLayout.HORIZONTAL);

            for (int c = 0; c < cols; c++) {
                String txt = c < cells.length ? cells[c] : "";
                TextView cell = new TextView(ctx);
                cell.setText(formatInline(ctx, txt));
                cell.setTextColor(isHeader ? TelemetryViews.INK3 : TelemetryViews.INK);
                cell.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
                cell.setTypeface(isHeader ? HakoFonts.monoMedium(ctx) : HakoFonts.mono(ctx));
                cell.setPadding(c == 0 ? 0 : dpx(ctx, 12), dpx(ctx, 8), dpx(ctx, 12), dpx(ctx, 8));
                cell.setMinWidth(dpx(ctx, 84));
                cell.setMaxWidth(dpx(ctx, 220));
                tr.addView(cell);
            }
            grid.addView(tr);

            if (r + 1 < rows.size()) {
                View hdiv = new View(ctx);
                hdiv.setBackgroundColor(TelemetryViews.LINE);
                grid.addView(hdiv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, Math.max(1, dpx(ctx, 1))));
            }
        }
        hsv.addView(grid);
        outer.addView(hsv);
        return outer;
    }

    private static TextView makeProseView(Context ctx, CharSequence text, boolean hasLinks) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextColor(TelemetryViews.INK);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        tv.setTypeface(HakoFonts.sans(ctx));
        tv.setLineSpacing(TelemetryViews.dp(ctx, 5.5f), 1.0f);
        if (hasLinks) {
            tv.setMovementMethod(LinkMovementMethod.getInstance());
            tv.setLinkTextColor(TelemetryViews.LIVE);
        } else {
            tv.setTextIsSelectable(true);
        }
        return tv;
    }

    private static SpannableStringBuilder formatInline(Context ctx, String text) {
        SpannableStringBuilder sb = new SpannableStringBuilder();
        int i = 0;
        int n = text.length();
        while (i < n) {
            char ch = text.charAt(i);
            if (ch == '`') {
                int end = text.indexOf('`', i + 1);
                if (end > i + 1) {
                    int s0 = sb.length();
                    sb.append(' ').append(text, i + 1, end).append(' ');
                    int s1 = sb.length();
                    sb.setSpan(new CustomTypefaceSpan(HakoFonts.mono(ctx)), s0, s1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    sb.setSpan(new BackgroundColorSpan(TelemetryViews.WELL), s0, s1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    sb.setSpan(new ForegroundColorSpan(TelemetryViews.INK), s0, s1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            }
            if (ch == '[') {
                int closeBr = text.indexOf("](", i + 1);
                if (closeBr > i + 1) {
                    int closePar = text.indexOf(')', closeBr + 2);
                    if (closePar > closeBr + 2) {
                        String label = text.substring(i + 1, closeBr);
                        String url = text.substring(closeBr + 2, closePar).trim();
                        if (url.startsWith("http://") || url.startsWith("https://")) {
                            appendLink(ctx, sb, label, url);
                            i = closePar + 1;
                            continue;
                        }
                    }
                }
            }
            if (ch == 'h' && (text.startsWith("https://", i) || text.startsWith("http://", i))) {
                int end = i;
                while (end < n && !Character.isWhitespace(text.charAt(end)) && ")]}>.,;".indexOf(text.charAt(end)) < 0) {
                    end++;
                }
                if (end > i + 8) {
                    String url = text.substring(i, end);
                    appendLink(ctx, sb, url, url);
                    i = end;
                    continue;
                }
            }
            if (ch == '*' && i + 1 < n && text.charAt(i + 1) == '*') {
                int end = text.indexOf("**", i + 2);
                if (end > i + 2) {
                    int s0 = sb.length();
                    sb.append(text, i + 2, end);
                    sb.setSpan(new CustomTypefaceSpan(HakoFonts.sansSemiBold(ctx)), s0, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 2;
                    continue;
                }
            }
            if (ch == '*' && i + 1 < n && text.charAt(i + 1) != ' ') {
                int end = text.indexOf('*', i + 1);
                if (end > i + 1 && text.charAt(end - 1) != ' ') {
                    int s0 = sb.length();
                    sb.append(text, i + 1, end);
                    sb.setSpan(new StyleSpan(Typeface.ITALIC), s0, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            }
            sb.append(ch);
            i++;
        }
        return sb;
    }

    private static void appendLink(Context ctx, SpannableStringBuilder sb, String label, String url) {
        int s0 = sb.length();
        sb.append(label);
        int s1 = sb.length();
        sb.setSpan(new ClickableSpan() {
            @Override
            public void onClick(View widget) {
                try {
                    Intent intent = new Intent(Intent.ACTION_VIEW, Uri.parse(url));
                    intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    ctx.startActivity(intent);
                } catch (Throwable ignored) {
                    Toast.makeText(ctx, "Cannot open link", Toast.LENGTH_SHORT).show();
                }
            }
        }, s0, s1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        sb.setSpan(new ForegroundColorSpan(TelemetryViews.LIVE), s0, s1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        sb.setSpan(new UnderlineSpan(), s0, s1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
    }

    /** Exact tokens.json codeSyntax: keyword white 500, comment/docstring ink3 IBM Plex Mono Italic, number warn. */
    private static CharSequence highlightCode(Context ctx, String code) {
        SpannableStringBuilder sb = new SpannableStringBuilder(code);
        Matcher m = CODE_TOKEN.matcher(code);
        Typeface monoMed = HakoFonts.monoMedium(ctx);
        Typeface monoIt = HakoFonts.monoItalic(ctx);
        while (m.find()) {
            String tok = m.group(1);
            int s = m.start(1);
            int e = m.end(1);
            if (tok.startsWith("//") || tok.startsWith("#") || tok.startsWith("\"\"\"") || tok.startsWith("'''")) {
                sb.setSpan(new ForegroundColorSpan(TelemetryViews.INK3), s, e, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                sb.setSpan(new CustomTypefaceSpan(monoIt), s, e, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            } else if (tok.startsWith("\"") || tok.startsWith("'")) {
                sb.setSpan(new ForegroundColorSpan(TelemetryViews.INK2), s, e, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            } else if (Character.isDigit(tok.charAt(0))) {
                sb.setSpan(new ForegroundColorSpan(TelemetryViews.WARN), s, e, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            } else if (KEYWORDS.contains(tok)) {
                sb.setSpan(new ForegroundColorSpan(TelemetryViews.WHITE), s, e, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                sb.setSpan(new CustomTypefaceSpan(monoMed), s, e, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            }
        }
        return sb;
    }
}
