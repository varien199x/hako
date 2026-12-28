package ai.pocketrs;

import android.app.Dialog;
import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.os.Build;
import android.text.Editable;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

import java.util.Locale;

/**
 * Hako · Sumi x Sigil Engine Inspector & System Prompt Editor matching Screens 10 and 11:
 * - `#0D0D0F` sheet straddled by Cybersigil divider
 * - Cut-10 telemetry well (`6.3` in 28sp `live` mono + `first token` + `#9DB4E0` sparkline)
 * - RAM & Context 2dp meters (binary GiB / MB)
 * - Cut-10 segmented controls for Context length (`512/1024/2048`) & Max tokens per reply (`64/128/256/512/1024`)
 * - Platform SeekBars tinted `ink` for Threads (`auto · 5`) & Temperature (`0.0..1.2`)
 * - Custom 46x26 cut-6 `CutSwitchView` for Speculative decoding
 * - System prompt row opening Screen 11 (`System prompt` sheet with `edited · not saved`, char count,
 *   `↺ Reset to default`, outlined `Cancel`, vermilion `Save`)
 * - Full-width outlined cut-8 `Clear context` button
 */
public final class InspectorSheetDialog {
    public static final String DEFAULT_SYSTEM_PROMPT =
        "You are Hako, a fast, private, concise local AI assistant.";

    public static final class EngineSnapshot {
        public String deviceSimd;
        public int logicalCores;
        public int recommendedThreads;
        public int activeThreads;
        public double availRamGb;
        public double totalRamGb;
        public int kvUsed;
        public int kvMax;
        public double kvMb;
        public String kvQuant;
        public String attachedDrafterMode;
        public String drafterName;
        public int specBlockSetting; // -1=Auto, 0=Off, 2..4
        public float temperature;
        public int maxTokens;
        public String systemPrompt;
        public boolean vulkanActive;
        public boolean isGenerating;
        public float[] tpsHistory;
        public int tpsHistoryCount;
        public double lastTps;
        public double lastTtftSec;
        public double lastAvgStep;
        public int cpuHwMaxMhz;
        public int cpuCapMhz;
        public boolean cpuClamped;
        public String cpuClockStatus;
    }

    public interface Callbacks {
        void onSetContextLength(int ctx);
        void onSetThreads(int threads);
        void onSetTemperature(float temp);
        void onSetMaxTokens(int maxTok);
        void onSetSpeculativeBlock(int blockSize); // -1=auto, 0=off
        void onSetSystemPrompt(String prompt);
        void onResetKv();
    }

    private final Context ctx;
    private final Dialog dialog;

    public InspectorSheetDialog(Context ctx, EngineSnapshot snap, Callbacks cb) {
        this.ctx = ctx;
        dialog = new Dialog(ctx);
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE);

        LinearLayout outer = new LinearLayout(ctx);
        outer.setOrientation(LinearLayout.VERTICAL);
        outer.setBackgroundColor(Color.TRANSPARENT);

        TelemetryViews.SigilDividerView sigil = new TelemetryViews.SigilDividerView(ctx);
        LinearLayout.LayoutParams sigLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dpx(28));
        sigLp.bottomMargin = -dpx(14);
        outer.addView(sigil, sigLp);

        LinearLayout sheet = new LinearLayout(ctx);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackgroundColor(TelemetryViews.SHEET);
        sheet.setPadding(dpx(20), dpx(24), dpx(20), dpx(18));

        // Header: Engine + Close
        LinearLayout hdr = new LinearLayout(ctx);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);

        TextView title = new TextView(ctx);
        title.setText("Engine");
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

        ScrollView scroll = new ScrollView(ctx);
        scroll.setVerticalScrollBarEnabled(false);
        LinearLayout body = new LinearLayout(ctx);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(0, dpx(4), 0, dpx(10));

        // Device headline + SIMD subline
        TextView devModel = new TextView(ctx);
        devModel.setText(Build.MODEL != null && !Build.MODEL.isEmpty() ? Build.MODEL : "Android Device");
        devModel.setTextColor(TelemetryViews.INK);
        devModel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        devModel.setTypeface(HakoFonts.sansSemiBold(ctx));
        body.addView(devModel);

        TextView devSub = new TextView(ctx);
        devSub.setText(String.format(
            Locale.US, "%s · %d cores%s",
            snap.deviceSimd, snap.logicalCores, snap.vulkanActive ? " · Vulkan" : ""
        ));
        devSub.setTextColor(TelemetryViews.INK3);
        devSub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        devSub.setTypeface(HakoFonts.mono(ctx));
        LinearLayout.LayoutParams dslp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        dslp.topMargin = dpx(3);
        dslp.bottomMargin = dpx(14);
        body.addView(devSub, dslp);

        // Live Telemetry cut-10 well card
        LinearLayout teleCard = new LinearLayout(ctx);
        teleCard.setOrientation(LinearLayout.VERTICAL);
        teleCard.setBackground(TelemetryViews.cut(ctx, TelemetryViews.CUT_CARD, TelemetryViews.WELL, 0));
        teleCard.setPadding(dpx(16), dpx(14), dpx(16), dpx(14));

        LinearLayout rateRow = new LinearLayout(ctx);
        rateRow.setOrientation(LinearLayout.HORIZONTAL);
        rateRow.setGravity(Gravity.BOTTOM);

        TextView bigRate = new TextView(ctx);
        bigRate.setText(snap.lastTps > 0.05 ? String.format(Locale.US, "%.1f", snap.lastTps) : "—");
        bigRate.setTextColor(TelemetryViews.LIVE);
        bigRate.setTextSize(TypedValue.COMPLEX_UNIT_SP, 28f);
        bigRate.setTypeface(HakoFonts.monoMedium(ctx));
        rateRow.addView(bigRate);

        TextView rateUnit = new TextView(ctx);
        rateUnit.setText("  tok/s decode");
        rateUnit.setTextColor(TelemetryViews.INK3);
        rateUnit.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        rateUnit.setTypeface(HakoFonts.mono(ctx));
        LinearLayout.LayoutParams rulp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        rulp.bottomMargin = dpx(4);
        rateRow.addView(rateUnit, rulp);

        TextView ttftTv = new TextView(ctx);
        ttftTv.setText(snap.lastTtftSec > 0.05
            ? String.format(Locale.US, "first token %.1f s", snap.lastTtftSec)
            : (snap.isGenerating ? "generating" : "ready"));
        ttftTv.setTextColor(TelemetryViews.INK3);
        ttftTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        ttftTv.setTypeface(HakoFonts.mono(ctx));
        LinearLayout.LayoutParams ttlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        ttlp.bottomMargin = dpx(4);
        rateRow.addView(ttftTv, ttlp);
        teleCard.addView(rateRow);

        TelemetryViews.SparklineView spark = new TelemetryViews.SparklineView(ctx);
        float minS = Float.MAX_VALUE, maxS = 0f;
        if (snap.tpsHistory != null && snap.tpsHistoryCount > 0) {
            spark.setSamples(snap.tpsHistory, snap.tpsHistoryCount);
            for (int i = 0; i < snap.tpsHistoryCount; i++) {
                if (snap.tpsHistory[i] < minS) minS = snap.tpsHistory[i];
                if (snap.tpsHistory[i] > maxS) maxS = snap.tpsHistory[i];
            }
        }
        LinearLayout.LayoutParams splp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dpx(44));
        splp.topMargin = dpx(8);
        splp.bottomMargin = dpx(8);
        teleCard.addView(spark, splp);

        LinearLayout spFoot = new LinearLayout(ctx);
        spFoot.setOrientation(LinearLayout.HORIZONTAL);
        TextView spL = new TextView(ctx);
        spL.setText(snap.tpsHistoryCount >= 2
            ? String.format(Locale.US, "%.1f to %.1f tok/s", minS, maxS)
            : "waiting for samples");
        spL.setTextColor(TelemetryViews.INK3);
        spL.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        spL.setTypeface(HakoFonts.mono(ctx));
        spFoot.addView(spL, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView spR = new TextView(ctx);
        spR.setText(snap.lastAvgStep > 1.01
            ? String.format(Locale.US, "%.2f tok per step", snap.lastAvgStep)
            : (snap.isGenerating && snap.attachedDrafterMode != null && snap.specBlockSetting != 0
                ? snap.attachedDrafterMode + " active"
                : "1.00 tok per step"));
        spR.setTextColor(TelemetryViews.INK3);
        spR.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        spR.setTypeface(HakoFonts.mono(ctx));
        spFoot.addView(spR);
        teleCard.addView(spFoot);

        LinearLayout.LayoutParams tclp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tclp.bottomMargin = dpx(14);
        body.addView(teleCard, tclp);

        // RAM & Context 2dp meters (binary GiB / MB)
        double usedRam = Math.max(0.0, snap.totalRamGb - snap.availRamGb);
        float ramFrac = snap.totalRamGb > 0.1 ? (float) (usedRam / snap.totalRamGb) : 0f;
        body.addView(makeMeterRow(
            "RAM",
            String.format(Locale.US, "%.2f GiB free of %.2f GiB", snap.availRamGb, snap.totalRamGb),
            ramFrac,
            snap.availRamGb < 1.8 ? TelemetryViews.ERR : TelemetryViews.INK2
        ));

        if (snap.cpuHwMaxMhz > 0 && snap.cpuClockStatus != null && !snap.cpuClockStatus.isEmpty()) {
            float clkFrac = Math.min(1.0f, Math.max(0.05f, (float) snap.cpuCapMhz / (float) snap.cpuHwMaxMhz));
            body.addView(makeMeterRow(
                "CPU Clock",
                snap.cpuClockStatus,
                clkFrac,
                snap.cpuClamped ? TelemetryViews.WARN : TelemetryViews.LIVE
            ));
        }

        float kvFrac = snap.kvMax > 0 ? (float) snap.kvUsed / (float) snap.kvMax : 0f;
        body.addView(makeMeterRow(
            "Context",
            String.format(Locale.US, "%d / %d tok · %.0f MB", snap.kvUsed, snap.kvMax, snap.kvMb),
            kvFrac,
            kvFrac > 0.85f ? TelemetryViews.WARN : TelemetryViews.LIVE
        ));

        // Context length segmented control
        body.addView(makeLabel("Context length"));
        body.addView(makeSegmentedRow(
            new String[] { "512", "1024", "2048" },
            snap.kvMax <= 512 ? 0 : (snap.kvMax <= 1024 ? 1 : 2),
            !snap.isGenerating,
            idx -> {
                int[] vals = { 512, 1024, 2048 };
                cb.onSetContextLength(vals[idx]);
                Toast.makeText(ctx, "Context set to " + vals[idx], Toast.LENGTH_SHORT).show();
            }
        ));

        // Max tokens per reply segmented control (64 / 128 / 256 / 512 / 1024)
        body.addView(makeLabel("Max tokens per reply"));
        int[] maxTokVals = { 64, 128, 256, 512, 1024 };
        int curMaxIdx = 2;
        for (int i = 0; i < maxTokVals.length; i++) {
            if (snap.maxTokens <= maxTokVals[i]) { curMaxIdx = i; break; }
            curMaxIdx = maxTokVals.length - 1;
        }
        body.addView(makeSegmentedRow(
            new String[] { "64", "128", "256", "512", "1024" },
            curMaxIdx,
            true,
            idx -> cb.onSetMaxTokens(maxTokVals[idx])
        ));

        // Threads slider
        int maxT = Math.max(2, Math.min(8, snap.logicalCores));
        TextView threadVal = new TextView(ctx);
        threadVal.setText(snap.activeThreads == snap.recommendedThreads
            ? ("auto · " + snap.activeThreads) : String.valueOf(snap.activeThreads));
        threadVal.setTextColor(TelemetryViews.INK);
        threadVal.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        threadVal.setTypeface(HakoFonts.monoMedium(ctx));
        body.addView(makeSliderHeader("Threads", threadVal));

        SeekBar threadSeek = makeStyledSeekBar(maxT - 1, Math.max(0, Math.min(maxT - 1, snap.activeThreads - 1)), !snap.isGenerating);
        threadSeek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar sb, int p, boolean fromUser) {
                int t = p + 1;
                threadVal.setText(t == snap.recommendedThreads ? ("auto · " + t) : String.valueOf(t));
                if (fromUser) cb.onSetThreads(t);
            }
            @Override public void onStartTrackingTouch(SeekBar sb) {}
            @Override public void onStopTrackingTouch(SeekBar sb) {}
        });
        body.addView(threadSeek);

        // Temperature slider (0.0 .. 1.2)
        TextView tempVal = new TextView(ctx);
        tempVal.setText(String.format(Locale.US, "%.1f", snap.temperature));
        tempVal.setTextColor(TelemetryViews.INK);
        tempVal.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        tempVal.setTypeface(HakoFonts.monoMedium(ctx));
        body.addView(makeSliderHeader("Temperature", tempVal));

        SeekBar tempSeek = makeStyledSeekBar(12, Math.max(0, Math.min(12, Math.round(snap.temperature * 10f))), true);
        tempSeek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar sb, int p, boolean fromUser) {
                float t = p * 0.1f;
                tempVal.setText(String.format(Locale.US, "%.1f", t));
                if (fromUser) cb.onSetTemperature(t);
            }
            @Override public void onStartTrackingTouch(SeekBar sb) {}
            @Override public void onStopTrackingTouch(SeekBar sb) {}
        });
        body.addView(tempSeek);

        // Hairline + Speculative decoding switch row
        body.addView(makeHairline(14));
        LinearLayout specRow = new LinearLayout(ctx);
        specRow.setOrientation(LinearLayout.HORIZONTAL);
        specRow.setGravity(Gravity.CENTER_VERTICAL);
        specRow.setMinimumHeight(dpx(56));

        LinearLayout specCol = new LinearLayout(ctx);
        specCol.setOrientation(LinearLayout.VERTICAL);
        TextView specTitle = new TextView(ctx);
        specTitle.setText("Speculative decoding");
        specTitle.setTextColor(TelemetryViews.INK);
        specTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        specTitle.setTypeface(HakoFonts.sansMedium(ctx));
        specCol.addView(specTitle);

        TextView specSub = new TextView(ctx);
        specSub.setText(snap.attachedDrafterMode != null
            ? (snap.attachedDrafterMode + " · block 3 · lossless verify")
            : "No companion drafter paired");
        specSub.setTextColor(TelemetryViews.INK3);
        specSub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        specSub.setTypeface(HakoFonts.mono(ctx));
        specCol.addView(specSub);
        specRow.addView(specCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        boolean specOn = snap.specBlockSetting != 0 && snap.attachedDrafterMode != null;
        TelemetryViews.CutSwitchView sw = new TelemetryViews.CutSwitchView(ctx, specOn);
        sw.setEnabled(!snap.isGenerating && snap.attachedDrafterMode != null);
        sw.setOnToggleListener(checked -> cb.onSetSpeculativeBlock(checked ? -1 : 0));
        specRow.addView(sw, new LinearLayout.LayoutParams(dpx(46), dpx(26)));
        body.addView(specRow);

        // Hairline + System prompt row (opens Screen 11 editor!)
        body.addView(makeHairline(0));
        final String[] curSys = { snap.systemPrompt != null ? snap.systemPrompt : DEFAULT_SYSTEM_PROMPT };
        LinearLayout sysRow = new LinearLayout(ctx);
        sysRow.setOrientation(LinearLayout.HORIZONTAL);
        sysRow.setGravity(Gravity.CENTER_VERTICAL);
        sysRow.setMinimumHeight(dpx(58));
        sysRow.setBackground(TelemetryViews.interactiveCut(ctx, 0f, 0, TelemetryViews.WELL, 0, 0));
        sysRow.setFocusable(true);

        LinearLayout sysCol = new LinearLayout(ctx);
        sysCol.setOrientation(LinearLayout.VERTICAL);
        TextView sysTitle = new TextView(ctx);
        sysTitle.setText("System prompt");
        sysTitle.setTextColor(TelemetryViews.INK);
        sysTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        sysTitle.setTypeface(HakoFonts.sansMedium(ctx));
        sysCol.addView(sysTitle);

        TextView sysPreview = new TextView(ctx);
        sysPreview.setText(curSys[0]);
        sysPreview.setTextColor(TelemetryViews.INK3);
        sysPreview.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        sysPreview.setTypeface(HakoFonts.sans(ctx));
        sysPreview.setSingleLine(true);
        sysPreview.setEllipsize(TextUtils.TruncateAt.END);
        sysCol.addView(sysPreview);
        sysRow.addView(sysCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView chev = new TextView(ctx);
        chev.setText("›");
        chev.setTextColor(TelemetryViews.INK3);
        chev.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f);
        chev.setPadding(dpx(10), 0, dpx(4), 0);
        sysRow.addView(chev);

        sysRow.setOnClickListener(v -> openSystemPromptSheet(curSys[0], updated -> {
            curSys[0] = updated;
            sysPreview.setText(updated);
            cb.onSetSystemPrompt(updated);
        }));
        body.addView(sysRow);
        body.addView(makeHairline(0));

        // Full-width outlined cut-8 `Clear context` button
        TextView clearBtn = new TextView(ctx);
        clearBtn.setText("Clear context");
        clearBtn.setTextColor(snap.isGenerating ? TelemetryViews.DISABLED : TelemetryViews.INK);
        clearBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        clearBtn.setTypeface(HakoFonts.sansSemiBold(ctx));
        clearBtn.setGravity(Gravity.CENTER);
        clearBtn.setMinHeight(dpx(48));
        clearBtn.setBackground(TelemetryViews.outlineButton(ctx, TelemetryViews.CUT_BUTTON,
            snap.isGenerating ? TelemetryViews.LINE : TelemetryViews.INK2));
        clearBtn.setEnabled(!snap.isGenerating);
        clearBtn.setFocusable(!snap.isGenerating);
        clearBtn.setOnClickListener(v -> {
            cb.onResetKv();
            dialog.dismiss();
        });
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        clp.topMargin = dpx(18);
        body.addView(clearBtn, clp);

        scroll.addView(body, new ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        sheet.addView(scroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        outer.addView(sheet, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        int screenH = ctx.getResources().getDisplayMetrics().heightPixels;
        int screenW = ctx.getResources().getDisplayMetrics().widthPixels;
        int targetH = Math.max(dpx(420), screenH - dpx(80));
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
    }

    private interface PromptSaveCallback {
        void onSave(String newPrompt);
    }

    /** Screen 11 System Prompt Editor sheet (`11-system-prompt-editor.png`). */
    private void openSystemPromptSheet(String initial, PromptSaveCallback onSave) {
        Dialog ed = new Dialog(ctx);
        ed.requestWindowFeature(Window.FEATURE_NO_TITLE);

        LinearLayout outer = new LinearLayout(ctx);
        outer.setOrientation(LinearLayout.VERTICAL);
        outer.setBackgroundColor(Color.TRANSPARENT);

        TelemetryViews.SigilDividerView sigil = new TelemetryViews.SigilDividerView(ctx);
        LinearLayout.LayoutParams sigLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dpx(28));
        sigLp.bottomMargin = -dpx(14);
        outer.addView(sigil, sigLp);

        LinearLayout sheet = new LinearLayout(ctx);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackgroundColor(TelemetryViews.SHEET);
        sheet.setPadding(dpx(20), dpx(24), dpx(20), dpx(20));

        LinearLayout hdr = new LinearLayout(ctx);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = new TextView(ctx);
        title.setText("System prompt");
        title.setTextColor(TelemetryViews.INK);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f);
        title.setTypeface(HakoFonts.sansSemiBold(ctx));
        hdr.addView(title, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView xBtn = new TextView(ctx);
        xBtn.setText("×");
        xBtn.setTextColor(TelemetryViews.INK2);
        xBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 22f);
        xBtn.setGravity(Gravity.CENTER);
        xBtn.setMinWidth(dpx(44));
        xBtn.setMinHeight(dpx(44));
        xBtn.setOnClickListener(v -> ed.dismiss());
        hdr.addView(xBtn);
        sheet.addView(hdr);

        TextView desc = new TextView(ctx);
        desc.setText("Hako reads this before every new chat. It is prefilled like any prompt, so a shorter one starts faster.");
        desc.setTextColor(TelemetryViews.INK2);
        desc.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        desc.setTypeface(HakoFonts.sans(ctx));
        desc.setLineSpacing(TelemetryViews.dp(ctx, 4f), 1.0f);
        LinearLayout.LayoutParams dlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        dlp.topMargin = dpx(6);
        dlp.bottomMargin = dpx(14);
        sheet.addView(desc, dlp);

        EditText input = new EditText(ctx);
        input.setText(initial);
        input.setTextColor(TelemetryViews.INK);
        input.setHint("Define assistant persona…");
        input.setHintTextColor(TelemetryViews.INK3);
        input.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        input.setTypeface(HakoFonts.sans(ctx));
        input.setLineSpacing(TelemetryViews.dp(ctx, 4.5f), 1.0f);
        input.setGravity(Gravity.TOP | Gravity.START);
        input.setMinLines(6);
        input.setMaxLines(10);
        input.setBackground(TelemetryViews.cut(ctx, TelemetryViews.CUT_CARD, TelemetryViews.SHEET, TelemetryViews.INK3));
        input.setPadding(dpx(16), dpx(14), dpx(16), dpx(14));
        sheet.addView(input, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Status row: `edited · not saved` (amber) left, `134 characters` right
        LinearLayout statRow = new LinearLayout(ctx);
        statRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams srlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        srlp.topMargin = dpx(10);

        TextView dirtyLbl = new TextView(ctx);
        dirtyLbl.setText("");
        dirtyLbl.setTextColor(TelemetryViews.WARN);
        dirtyLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        dirtyLbl.setTypeface(HakoFonts.mono(ctx));
        statRow.addView(dirtyLbl, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView charLbl = new TextView(ctx);
        charLbl.setText(initial.length() + " characters");
        charLbl.setTextColor(TelemetryViews.INK3);
        charLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        charLbl.setTypeface(HakoFonts.mono(ctx));
        statRow.addView(charLbl);
        sheet.addView(statRow, srlp);

        input.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int a, int b, int c) {}
            @Override public void onTextChanged(CharSequence s, int a, int b, int c) {
                String cur = s.toString();
                charLbl.setText(cur.length() + " characters");
                dirtyLbl.setText(cur.equals(initial) ? "" : "edited · not saved");
            }
            @Override public void afterTextChanged(Editable s) {}
        });

        TextView resetDef = new TextView(ctx);
        resetDef.setText("↺  Reset to default");
        resetDef.setTextColor(TelemetryViews.INK);
        resetDef.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        resetDef.setTypeface(HakoFonts.sansMedium(ctx));
        resetDef.setMinHeight(dpx(40));
        resetDef.setGravity(Gravity.CENTER_VERTICAL);
        resetDef.setFocusable(true);
        resetDef.setOnClickListener(v -> input.setText(DEFAULT_SYSTEM_PROMPT));
        LinearLayout.LayoutParams rdlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rdlp.topMargin = dpx(8);
        sheet.addView(resetDef, rdlp);

        View flex = new View(ctx);
        sheet.addView(flex, new LinearLayout.LayoutParams(1, 0, 1f));

        // Bottom right-aligned Cancel (outlined cut-8) + Save (vermilion cut-8)
        LinearLayout actions = new LinearLayout(ctx);
        actions.setOrientation(LinearLayout.HORIZONTAL);
        actions.setGravity(Gravity.END);

        TextView cancel = new TextView(ctx);
        cancel.setText("Cancel");
        cancel.setTextColor(TelemetryViews.INK);
        cancel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        cancel.setTypeface(HakoFonts.sansSemiBold(ctx));
        cancel.setMinHeight(dpx(44));
        cancel.setGravity(Gravity.CENTER);
        cancel.setBackground(TelemetryViews.outlineButton(ctx, TelemetryViews.CUT_BUTTON, TelemetryViews.INK2));
        cancel.setPadding(dpx(18), dpx(10), dpx(18), dpx(10));
        cancel.setFocusable(true);
        cancel.setOnClickListener(v -> ed.dismiss());
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        clp.rightMargin = dpx(10);
        actions.addView(cancel, clp);

        TextView save = new TextView(ctx);
        save.setText("Save");
        save.setTextColor(TelemetryViews.ON_SEAL);
        save.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        save.setTypeface(HakoFonts.sansSemiBold(ctx));
        save.setMinHeight(dpx(44));
        save.setGravity(Gravity.CENTER);
        save.setBackground(TelemetryViews.sealButton(ctx, TelemetryViews.CUT_BUTTON));
        save.setPadding(dpx(22), dpx(10), dpx(22), dpx(10));
        save.setFocusable(true);
        save.setOnClickListener(v -> {
            String txt = input.getText().toString().trim();
            if (txt.isEmpty()) txt = DEFAULT_SYSTEM_PROMPT;
            onSave.onSave(txt);
            ed.dismiss();
            Toast.makeText(ctx, "System prompt saved", Toast.LENGTH_SHORT).show();
        });
        actions.addView(save);
        sheet.addView(actions);

        outer.addView(sheet, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        int screenH = ctx.getResources().getDisplayMetrics().heightPixels;
        int screenW = ctx.getResources().getDisplayMetrics().widthPixels;
        int targetH = Math.max(dpx(420), screenH - dpx(86));
        int targetW = Math.min(screenW, dpx(720));
        outer.setLayoutParams(new ViewGroup.LayoutParams(targetW, targetH));
        ed.setContentView(outer);

        Window w = ed.getWindow();
        if (w != null) {
            w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            w.setGravity(Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
            w.setLayout(targetW, targetH);
            w.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
            w.clearFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND);
            w.addFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND);
            w.setDimAmount(0.72f);
        }
        ed.show();
    }

    public void show() { dialog.show(); }

    private View makeMeterRow(String label, String val, float frac, int color) {
        LinearLayout wrap = new LinearLayout(ctx);
        wrap.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams wlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        wlp.bottomMargin = dpx(12);
        wrap.setLayoutParams(wlp);

        LinearLayout row = new LinearLayout(ctx);
        row.setOrientation(LinearLayout.HORIZONTAL);
        TextView l = new TextView(ctx);
        l.setText(label);
        l.setTextColor(TelemetryViews.INK);
        l.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        l.setTypeface(HakoFonts.sansMedium(ctx));
        row.addView(l, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView v = new TextView(ctx);
        v.setText(val);
        v.setTextColor(TelemetryViews.INK3);
        v.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        v.setTypeface(HakoFonts.mono(ctx));
        row.addView(v);
        wrap.addView(row);

        TelemetryViews.MeterBarView bar = new TelemetryViews.MeterBarView(ctx);
        bar.setValue(frac, color);
        LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dpx(2));
        blp.topMargin = dpx(6);
        wrap.addView(bar, blp);
        return wrap;
    }

    private TextView makeLabel(String text) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextColor(TelemetryViews.INK);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tv.setTypeface(HakoFonts.sansMedium(ctx));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dpx(8);
        lp.bottomMargin = dpx(7);
        tv.setLayoutParams(lp);
        return tv;
    }

    private View makeSliderHeader(String label, TextView valueView) {
        LinearLayout row = new LinearLayout(ctx);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dpx(12);
        lp.bottomMargin = dpx(4);
        row.setLayoutParams(lp);

        TextView l = new TextView(ctx);
        l.setText(label);
        l.setTextColor(TelemetryViews.INK);
        l.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        l.setTypeface(HakoFonts.sansMedium(ctx));
        row.addView(l, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        row.addView(valueView);
        return row;
    }

    private SeekBar makeStyledSeekBar(int max, int progress, boolean enabled) {
        SeekBar sb = new SeekBar(ctx);
        sb.setMax(max);
        sb.setProgress(progress);
        sb.setEnabled(enabled);
        int tint = enabled ? TelemetryViews.INK : TelemetryViews.DISABLED;
        sb.setThumbTintList(ColorStateList.valueOf(tint));
        sb.setProgressTintList(ColorStateList.valueOf(tint));
        sb.setProgressBackgroundTintList(ColorStateList.valueOf(TelemetryViews.LINE));
        return sb;
    }

    private View makeHairline(int topMarginDp) {
        View v = new View(ctx);
        v.setBackgroundColor(TelemetryViews.LINE);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, Math.max(1, dpx(1)));
        if (topMarginDp > 0) lp.topMargin = dpx(topMarginDp);
        v.setLayoutParams(lp);
        return v;
    }

    private interface IntConsumer { void accept(int idx); }

    private View makeSegmentedRow(String[] labels, int initialIdx, boolean enabled, IntConsumer onSelect) {
        LinearLayout row = new LinearLayout(ctx);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setBackground(TelemetryViews.cut(ctx, TelemetryViews.CUT_CARD, TelemetryViews.WELL, 0));
        row.setPadding(dpx(4), dpx(4), dpx(4), dpx(4));

        TextView[] items = new TextView[labels.length];
        final int[] cur = { initialIdx };

        Runnable paint = () -> {
            for (int i = 0; i < items.length; i++) {
                boolean sel = (i == cur[0]);
                items[i].setEnabled(enabled);
                if (!enabled) {
                    items[i].setBackground(sel ? TelemetryViews.cut(ctx, TelemetryViews.CUT_SEGMENT, TelemetryViews.LINE, 0) : null);
                    items[i].setTextColor(TelemetryViews.DISABLED);
                } else {
                    items[i].setBackground(TelemetryViews.interactiveCut(
                        ctx,
                        TelemetryViews.CUT_SEGMENT,
                        sel ? TelemetryViews.LINE : 0,
                        TelemetryViews.SEGMENT_PRESSED,
                        0,
                        0
                    ));
                    items[i].setTextColor(sel ? TelemetryViews.INK : TelemetryViews.INK2);
                    items[i].setTypeface(sel ? HakoFonts.monoMedium(ctx) : HakoFonts.mono(ctx));
                }
            }
        };

        for (int i = 0; i < labels.length; i++) {
            final int idx = i;
            TextView tv = new TextView(ctx);
            tv.setText(labels[i]);
            tv.setGravity(Gravity.CENTER);
            tv.setMinHeight(dpx(36));
            tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
            tv.setFocusable(enabled);
            tv.setOnClickListener(v -> {
                if (!enabled) {
                    Toast.makeText(ctx, "Stop generation before changing this parameter.", Toast.LENGTH_SHORT).show();
                    return;
                }
                cur[0] = idx;
                paint.run();
                onSelect.accept(idx);
            });
            items[i] = tv;
            row.addView(tv, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        }
        paint.run();
        return row;
    }

    private int dpx(float v) {
        return TelemetryViews.dpx(ctx, v);
    }
}
