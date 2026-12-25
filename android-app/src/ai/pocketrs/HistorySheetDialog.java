package ai.pocketrs;

import android.app.Dialog;
import android.content.Context;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.text.TextUtils;
import android.text.format.DateUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * Hako · Sumi x Sigil Saved Chats sheet matching Screen 12 (`12-saved-chats.png`):
 * - `#0D0D0F` sheet with Cybersigil divider straddling top edge
 * - Full-width vermilion cut-8 `+ New chat` primary action
 * - Hairline-separated chat list (`title`, `◆ open` live indicator, `model · date`, trash icon)
 * - Pinned bottom footer (`N chats · saved on this phone` | `files/chats`)
 */
public final class HistorySheetDialog {
    public interface Callbacks {
        List<ChatStore.ThreadSummary> listThreads();
        String getActiveThreadId();
        void onNewChat();
        void onOpenThread(String id);
        void onDeleteThread(String id);
    }

    private final Context ctx;
    private final Callbacks cb;
    private final Dialog dialog;
    private final LinearLayout listBox;
    private final TextView footerLeft;
    private final SimpleDateFormat fmt = new SimpleDateFormat("MMM d", Locale.US);

    public HistorySheetDialog(Context ctx, Callbacks cb) {
        this.ctx = ctx;
        this.cb = cb;
        this.dialog = new Dialog(ctx);
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE);

        LinearLayout outer = new LinearLayout(ctx);
        outer.setOrientation(LinearLayout.VERTICAL);
        outer.setBackgroundColor(Color.TRANSPARENT);

        // Sigil divider straddling sheet top edge
        TelemetryViews.SigilDividerView sigil = new TelemetryViews.SigilDividerView(ctx);
        LinearLayout.LayoutParams sigLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dpx(28));
        sigLp.bottomMargin = -dpx(14);
        outer.addView(sigil, sigLp);

        LinearLayout sheet = new LinearLayout(ctx);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackgroundColor(TelemetryViews.SHEET);
        sheet.setPadding(dpx(20), dpx(24), dpx(20), dpx(20));

        // Header: Logs + Close (44dp target)
        LinearLayout hdr = new LinearLayout(ctx);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);

        TextView title = new TextView(ctx);
        title.setText("Logs");
        title.setTextColor(TelemetryViews.INK);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        title.setTypeface(HakoFonts.sansSemiBold(ctx));
        hdr.addView(title, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView closeBtn = new TextView(ctx);
        closeBtn.setText("×");
        closeBtn.setTextColor(TelemetryViews.INK2);
        closeBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 22);
        closeBtn.setGravity(Gravity.CENTER);
        closeBtn.setMinWidth(dpx(44));
        closeBtn.setMinHeight(dpx(44));
        closeBtn.setBackground(TelemetryViews.interactiveCut(ctx, TelemetryViews.CUT_CHIP, 0, TelemetryViews.WELL, 0, 0));
        closeBtn.setFocusable(true);
        closeBtn.setOnClickListener(v -> dialog.dismiss());
        hdr.addView(closeBtn);
        sheet.addView(hdr);

        // Full-width vermilion cut-8 `+ New chat` button
        TextView newBtn = new TextView(ctx);
        newBtn.setText("+  New chat");
        newBtn.setTextColor(TelemetryViews.ON_SEAL);
        newBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        newBtn.setTypeface(HakoFonts.sansSemiBold(ctx));
        newBtn.setGravity(Gravity.CENTER);
        newBtn.setMinHeight(dpx(48));
        newBtn.setBackground(TelemetryViews.sealButton(ctx, TelemetryViews.CUT_BUTTON));
        newBtn.setFocusable(true);
        newBtn.setOnClickListener(v -> {
            dialog.dismiss();
            cb.onNewChat();
        });
        LinearLayout.LayoutParams nlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        nlp.topMargin = dpx(12);
        nlp.bottomMargin = dpx(14);
        sheet.addView(newBtn, nlp);

        ScrollView scroll = new ScrollView(ctx);
        scroll.setVerticalScrollBarEnabled(false);
        listBox = new LinearLayout(ctx);
        listBox.setOrientation(LinearLayout.VERTICAL);
        scroll.addView(listBox, new ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        sheet.addView(scroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // Bottom footer matching Screen 12
        LinearLayout foot = new LinearLayout(ctx);
        foot.setOrientation(LinearLayout.HORIZONTAL);
        foot.setPadding(0, dpx(12), 0, 0);

        footerLeft = new TextView(ctx);
        footerLeft.setTextColor(TelemetryViews.INK3);
        footerLeft.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        footerLeft.setTypeface(HakoFonts.mono(ctx));
        foot.addView(footerLeft, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView footerRight = new TextView(ctx);
        footerRight.setText("files/chats");
        footerRight.setTextColor(TelemetryViews.INK3);
        footerRight.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        footerRight.setTypeface(HakoFonts.mono(ctx));
        foot.addView(footerRight);
        sheet.addView(foot);

        outer.addView(sheet, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        int screenH = ctx.getResources().getDisplayMetrics().heightPixels;
        int screenW = ctx.getResources().getDisplayMetrics().widthPixels;
        int targetH = Math.max(dpx(360), screenH - dpx(86));
        int targetW = Math.min(screenW, dpx(720));
        outer.setLayoutParams(new ViewGroup.LayoutParams(targetW, targetH));
        dialog.setContentView(outer);

        Window w = dialog.getWindow();
        if (w != null) {
            w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            w.setGravity(Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
            w.setLayout(targetW, targetH);
            w.clearFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND);
            w.addFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND);
            w.setDimAmount(0.62f);
        }

        renderList();
    }

    public void show() {
        dialog.show();
    }

    private String relativeDate(long ms) {
        if (DateUtils.isToday(ms)) return "today";
        if (DateUtils.isToday(ms + DateUtils.DAY_IN_MILLIS)) return "yesterday";
        return fmt.format(new Date(ms));
    }

    private void renderList() {
        listBox.removeAllViews();
        List<ChatStore.ThreadSummary> items = cb.listThreads();
        String activeId = cb.getActiveThreadId();
        footerLeft.setText(String.format(Locale.US, "%d %s · saved on this phone",
            items.size(), items.size() == 1 ? "chat" : "chats"));

        if (items.isEmpty()) {
            TextView empty = new TextView(ctx);
            empty.setText("No saved chats yet. Every conversation you start is stored on this phone.");
            empty.setTextColor(TelemetryViews.INK3);
            empty.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            empty.setTypeface(HakoFonts.sans(ctx));
            empty.setPadding(0, dpx(12), 0, dpx(12));
            listBox.addView(empty);
            return;
        }

        View topRule = new View(ctx);
        topRule.setBackgroundColor(TelemetryViews.LINE);
        listBox.addView(topRule, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, Math.max(1, dpx(1))));

        for (ChatStore.ThreadSummary s : items) {
            boolean isOpen = s.id.equals(activeId);

            LinearLayout row = new LinearLayout(ctx);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setBackground(TelemetryViews.interactiveCut(ctx, 0f, 0, TelemetryViews.WELL, 0, 0));
            row.setPadding(dpx(2), dpx(13), dpx(2), dpx(13));
            row.setFocusable(true);
            row.setOnClickListener(v -> {
                dialog.dismiss();
                cb.onOpenThread(s.id);
            });

            LinearLayout col = new LinearLayout(ctx);
            col.setOrientation(LinearLayout.VERTICAL);

            // Title line + optional `◆ open`
            LinearLayout titleRow = new LinearLayout(ctx);
            titleRow.setOrientation(LinearLayout.HORIZONTAL);
            titleRow.setGravity(Gravity.CENTER_VERTICAL);

            TextView t = new TextView(ctx);
            t.setText(s.title);
            t.setTextColor(TelemetryViews.INK);
            t.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
            t.setTypeface(HakoFonts.sansMedium(ctx));
            t.setSingleLine(true);
            t.setEllipsize(TextUtils.TruncateAt.END);
            LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
                isOpen ? ViewGroup.LayoutParams.WRAP_CONTENT : ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            );
            if (isOpen) {
                tlp.weight = 1f;
                tlp.width = 0;
            }
            titleRow.addView(t, tlp);

            if (isOpen) {
                TelemetryViews.DiamondView d = new TelemetryViews.DiamondView(ctx, TelemetryViews.LIVE);
                LinearLayout.LayoutParams dlp = new LinearLayout.LayoutParams(dpx(6), dpx(6));
                dlp.leftMargin = dpx(8);
                dlp.rightMargin = dpx(5);
                titleRow.addView(d, dlp);

                TextView openLbl = new TextView(ctx);
                openLbl.setText("open");
                openLbl.setTextColor(TelemetryViews.LIVE);
                openLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
                openLbl.setTypeface(HakoFonts.monoMedium(ctx));
                titleRow.addView(openLbl);
            }
            col.addView(titleRow);

            TextView meta = new TextView(ctx);
            meta.setText(String.format(
                Locale.US, "%d msg · %s · %s",
                s.turnCount,
                s.modelName.isEmpty() ? "local" : s.modelName,
                relativeDate(s.updatedMs)
            ));
            meta.setTextColor(TelemetryViews.INK3);
            meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            meta.setTypeface(HakoFonts.mono(ctx));
            LinearLayout.LayoutParams mlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            mlp.topMargin = dpx(4);
            col.addView(meta, mlp);

            row.addView(col, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            TextView del = new TextView(ctx);
            del.setText("⌫");
            del.setTextColor(TelemetryViews.INK3);
            del.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f);
            del.setGravity(Gravity.CENTER);
            del.setMinWidth(dpx(44));
            del.setMinHeight(dpx(44));
            del.setBackground(TelemetryViews.interactiveCut(ctx, TelemetryViews.CUT_CHIP, 0, TelemetryViews.LINE, 0, 0));
            del.setFocusable(true);
            del.setOnClickListener(v -> {
                cb.onDeleteThread(s.id);
                renderList();
            });
            row.addView(del);
            listBox.addView(row);

            View sep = new View(ctx);
            sep.setBackgroundColor(TelemetryViews.LINE);
            listBox.addView(sep, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, Math.max(1, dpx(1))));
        }
    }

    private int dpx(float v) {
        return TelemetryViews.dpx(ctx, v);
    }
}
