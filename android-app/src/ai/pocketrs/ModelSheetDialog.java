package ai.pocketrs;

import android.app.Dialog;
import android.content.Context;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.os.StatFs;
import android.text.InputType;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONObject;

import java.io.File;
import java.util.List;
import java.util.Locale;

/**
 * Hako · Sumi x Sigil Models sheet & Delete Confirmation dialog matching Screens 07, 08, and 09:
 * - `#0D0D0F` sheet straddled by Cybersigil divider, `models X.X GiB` / `Y.Y GiB free` bar
 * - Unified scroll: `On this phone` (loaded card gets 1dp `ink2` outline + `◆ loaded` + trash;
 *   others get vermilion `Load` cut-7) + `Pull from Hugging Face` (all 5 download states in place +
 *   dashed custom .gguf URL input)
 * - Screen 09 Delete Confirmation dialog (`348dp`, cut-14, `#8B909B` outline, drafter checkbox
 *   dynamically updating total freed GiB on the vermilion `Delete X.XX GiB` button)
 */
public final class ModelSheetDialog {
    public enum DlVisualState {
        NONE, IN_PROGRESS, PAUSED, FINISHED, FAILED, INSUFFICIENT_STORAGE
    }

    public static final class DownloadUiState {
        public DlVisualState state = DlVisualState.NONE;
        public String fileName = "";
        public String displayName = "";
        public String quantTag = "";
        public String url = "";
        public File completedFile = null;
        public long downloaded = 0L;
        public long total = 0L;
        public double mbPerSec = 0.0;
        public int streams = 4;
        public String errorMsg = "";
    }

    public interface Callbacks {
        List<File> discoverModels();
        File findCompanionDrafter(File modelFile);
        String getLoadedModelPath();
        void onSelectModel(File file);
        void onDeleteModel(File file, boolean alsoDeleteDrafter);
        void onStartDownload(String displayName, String quantTag, String fileName, String url, long expectedBytes);
        void onPauseDownload();
        void onResumeDownload();
        void onCancelDownload();
        void onRetryDownload();
        DownloadUiState getDownloadUiState();
    }

    // { DisplayName, Quant, FileName, URL, ExactBytes }
    // Ordered by recommended Hako default tiers: Universal Default -> Fast/Battery -> Flagship 16GB+ -> Additional.
    public static final String[][] HF_CATALOG = new String[][] {
        {
            "Qwen3 4B Instruct 2507",
            "Default · Q4_K_M · Non-Thinking",
            "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            "2497281120"
        },
        {
            "LFM3 1.7B",
            "Fast · QAD Q4_0 · Hybrid Conv+Attn",
            "LFM3-1.7B-QAD-Q4_0.gguf",
            "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf",
            "1049615680"
        },
        {
            "LFM2.5 8B A1B",
            "1B-Active MoE · Q4_0 · Fast Under Clamp",
            "LFM2.5-8B-A1B-Q4_0.gguf",
            "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_0.gguf",
            "4844678368"
        },
        {
            "MiniCPM5 15B",
            "Flagship 16GB+ · Q4_K_M · MoE 15B-A2.5B",
            "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
            "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
            "9115883936"
        },
        {
            "Inkling 2 Mini",
            "GSQ-RCO · IQ2_S",
            "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
            "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
            "8975863424"
        },
        {
            "DSpark Drafter (Inkling 2 Mini)",
            "Q8_0 · Drafter",
            "dspark-Inkling-2-Mini-Q8_0.gguf",
            "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/dspark-Inkling-2-Mini-Q8_0.gguf",
            "404128576"
        },
        {
            "Muse Glimmer 1.5 30B",
            "IQ2_M",
            "muse-glimmer-1.5-30b-w15872-IQ2_M.gguf",
            "https://huggingface.co/nikkikaelar/muse-glimmer-1.5-30b-mobile/resolve/main/muse-glimmer-1.5-30b-w15872-IQ2_M.gguf",
            "8685233536"
        },
        {
            "DFlash-2 Drafter (Muse Glimmer)",
            "Q4_K · Drafter",
            "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "1883980192"
        },
        {
            "Qwen3 4B Instruct",
            "Q4_K_M",
            "Qwen3-4B-Q4_K_M.gguf",
            "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
            "2497280256"
        },
        {
            "SmolLM2 135M Instruct",
            "Q4_K_M",
            "SmolLM2-135M-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf",
            "105454432"
        }
    };

    /**
     * Recommended out-of-the-box default model by device RAM tier:
     * - Universal Default (>= 6.5 GiB RAM): Qwen3 4B Instruct 2507 (Q4_K_M, 2.33 GiB)
     * - Fast / Low-RAM Default (< 6.5 GiB RAM): LFM3 1.7B (QAD Q4_0, 1,001 MiB)
     */
    public static String[] recommendedCatalogEntry(double totalRamGiB) {
        if (totalRamGiB > 0.0 && totalRamGiB < 6.5) {
            return HF_CATALOG[1]; // LFM3 1.7B
        }
        return HF_CATALOG[0]; // Qwen3 4B Instruct 2507
    }

    private final Context ctx;
    private final Callbacks cb;
    private final Dialog dialog;
    private final ScrollView scroll;
    private final LinearLayout contentList;
    private LinearLayout dlCardHost;
    private View pullSectionHeader;
    private String lastRenderedDlFile = "";

    public ModelSheetDialog(Context ctx, Callbacks cb, boolean scrollToPull) {
        this.ctx = ctx;
        this.cb = cb;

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

        // Title bar: Models + close (44dp target)
        LinearLayout hdr = new LinearLayout(ctx);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);

        TextView title = new TextView(ctx);
        title.setText("Models");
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

        scroll = new ScrollView(ctx);
        scroll.setVerticalScrollBarEnabled(false);
        contentList = new LinearLayout(ctx);
        contentList.setOrientation(LinearLayout.VERTICAL);
        contentList.setPadding(0, dpx(6), 0, dpx(10));
        scroll.addView(contentList, new ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        sheet.addView(scroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        outer.addView(sheet, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        int screenH = ctx.getResources().getDisplayMetrics().heightPixels;
        int screenW = ctx.getResources().getDisplayMetrics().widthPixels;
        int targetH = Math.max(dpx(400), screenH - dpx(86));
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

        renderContent();
        if (scrollToPull && pullSectionHeader != null) {
            scroll.post(() -> scroll.smoothScrollTo(0, pullSectionHeader.getTop()));
        }
    }

    public void show() { dialog.show(); }
    public boolean isShowing() { return dialog.isShowing(); }
    public void dismiss() { dialog.dismiss(); }

    public void refresh() {
        if (dialog.isShowing()) renderContent();
    }

    public void refreshDownloadCard() {
        if (!dialog.isShowing()) return;
        DownloadUiState st = cb.getDownloadUiState();
        String curFile = (st != null && st.state != DlVisualState.NONE && st.fileName != null) ? st.fileName : "";
        if (!curFile.equals(lastRenderedDlFile)) {
            renderContent();
            return;
        }
        if (dlCardHost != null) rebuildDownloadCardInto(dlCardHost);
        else renderContent();
    }

    private long getFreeStorageBytes() {
        try {
            return new StatFs(ctx.getFilesDir().getAbsolutePath()).getAvailableBytes();
        } catch (Throwable ignored) {
            return Long.MAX_VALUE;
        }
    }

    private void renderContent() {
        contentList.removeAllViews();

        List<File> localFiles = cb.discoverModels();
        long modelsTotalBytes = 0L;
        for (File f : localFiles) {
            modelsTotalBytes += f.length();
            File d = cb.findCompanionDrafter(f);
            if (d != null) modelsTotalBytes += d.length();
        }
        long freeBytes = getFreeStorageBytes();
        long totalDiskBytes = 1L;
        try { totalDiskBytes = Math.max(1L, new StatFs(ctx.getFilesDir().getAbsolutePath()).getTotalBytes()); } catch (Throwable ignored) {}

        // Top storage bar matching Screen 07 (`models 18.5 GiB` | `83.8 GiB free`)
        TelemetryViews.MeterBarView storageBar = new TelemetryViews.MeterBarView(ctx);
        float modelFrac = (float) Math.min(1.0, (double) modelsTotalBytes / (double) totalDiskBytes);
        storageBar.setValue(modelFrac, TelemetryViews.INK);
        LinearLayout.LayoutParams sblp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dpx(2));
        sblp.topMargin = dpx(4);
        contentList.addView(storageBar, sblp);

        LinearLayout storRow = new LinearLayout(ctx);
        storRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams srlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        srlp.topMargin = dpx(7);
        srlp.bottomMargin = dpx(18);
        TextView storL = new TextView(ctx);
        storL.setText("models " + TelemetryViews.formatSize(modelsTotalBytes));
        storL.setTextColor(TelemetryViews.INK3);
        storL.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        storL.setTypeface(HakoFonts.mono(ctx));
        storRow.addView(storL, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView storR = new TextView(ctx);
        storR.setText(TelemetryViews.formatSize(freeBytes) + " free");
        storR.setTextColor(TelemetryViews.INK3);
        storR.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        storR.setTypeface(HakoFonts.mono(ctx));
        storRow.addView(storR);
        contentList.addView(storRow, srlp);

        // Section 1: On this phone
        contentList.addView(makeSectionHeading("On this phone"));
        if (localFiles.isEmpty()) {
            TextView none = new TextView(ctx);
            none.setText("No models saved on this phone yet.");
            none.setTextColor(TelemetryViews.INK3);
            none.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            none.setTypeface(HakoFonts.sans(ctx));
            LinearLayout.LayoutParams nlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            nlp.bottomMargin = dpx(18);
            contentList.addView(none, nlp);
        } else {
            String loadedPath = cb.getLoadedModelPath();
            for (File f : localFiles) {
                contentList.addView(buildLocalModelCard(f, loadedPath != null && loadedPath.equals(f.getAbsolutePath())));
            }
        }

        // Section 2: Pull from Hugging Face
        pullSectionHeader = makeSectionHeading("Pull from Hugging Face");
        LinearLayout.LayoutParams pshLp = (LinearLayout.LayoutParams) pullSectionHeader.getLayoutParams();
        pshLp.topMargin = dpx(12);
        contentList.addView(pullSectionHeader);

        // Active / Paused / Finished / Failed / No-Storage download card host
        dlCardHost = new LinearLayout(ctx);
        dlCardHost.setOrientation(LinearLayout.VERTICAL);
        rebuildDownloadCardInto(dlCardHost);
        contentList.addView(dlCardHost);

        // Catalog cards (skip any model already on disk or currently shown in dlCardHost)
        java.util.HashSet<String> installedNames = new java.util.HashSet<>();
        for (File f : localFiles) {
            installedNames.add(f.getName().toLowerCase(Locale.US));
            File d = cb.findCompanionDrafter(f);
            if (d != null) installedNames.add(d.getName().toLowerCase(Locale.US));
        }
        DownloadUiState curDl = cb.getDownloadUiState();
        String activeDlFile = (curDl != null && curDl.state != DlVisualState.NONE) ? curDl.fileName : "";
        lastRenderedDlFile = activeDlFile != null ? activeDlFile : "";
        for (String[] item : HF_CATALOG) {
            if (item[2].equals(activeDlFile)) continue;
            if (installedNames.contains(item[2].toLowerCase(Locale.US))) continue;
            contentList.addView(buildCatalogCard(item));
        }

        // Dashed custom .gguf link box matching Screen 07 bottom
        contentList.addView(buildCustomUrlBox());
    }

    private TextView makeSectionHeading(String text) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextColor(TelemetryViews.INK2);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tv.setTypeface(HakoFonts.sansMedium(ctx));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dpx(10);
        tv.setLayoutParams(lp);
        return tv;
    }

    private View buildLocalModelCard(File f, boolean isLoaded) {
        File drafter = cb.findCompanionDrafter(f);
        String fit = classifyFit(f.length());
        int fitCol = fitColor(fit);

        LinearLayout card = new LinearLayout(ctx);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(TelemetryViews.cut(
            ctx,
            TelemetryViews.CUT_CARD,
            isLoaded ? TelemetryViews.SHEET : TelemetryViews.WELL,
            isLoaded ? TelemetryViews.INK2 : 0
        ));
        card.setPadding(dpx(16), dpx(14), dpx(12), dpx(14));
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        clp.bottomMargin = dpx(12);
        card.setLayoutParams(clp);

        // Top row: Name + Loaded/Load + Trash icon
        LinearLayout top = new LinearLayout(ctx);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);

        TextView name = new TextView(ctx);
        name.setText(prettyModelName(f.getName()));
        name.setTextColor(TelemetryViews.INK);
        name.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f);
        name.setTypeface(HakoFonts.sansSemiBold(ctx));
        name.setSingleLine(true);
        name.setEllipsize(TextUtils.TruncateAt.END);
        LinearLayout.LayoutParams nlp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        nlp.rightMargin = dpx(8);
        top.addView(name, nlp);

        if (isLoaded) {
            TelemetryViews.DiamondView d = new TelemetryViews.DiamondView(ctx, TelemetryViews.LIVE);
            LinearLayout.LayoutParams dlp = new LinearLayout.LayoutParams(dpx(6), dpx(6));
            dlp.rightMargin = dpx(5);
            top.addView(d, dlp);

            TextView lbl = new TextView(ctx);
            lbl.setText("loaded");
            lbl.setTextColor(TelemetryViews.LIVE);
            lbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
            lbl.setTypeface(HakoFonts.monoMedium(ctx));
            LinearLayout.LayoutParams llp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            llp.rightMargin = dpx(6);
            top.addView(lbl, llp);
        } else {
            boolean blocked = "Too Large".equalsIgnoreCase(fit);
            TextView loadBtn = new TextView(ctx);
            loadBtn.setText("Load");
            loadBtn.setTextColor(blocked ? TelemetryViews.DISABLED : TelemetryViews.ON_SEAL);
            loadBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
            loadBtn.setTypeface(HakoFonts.sansSemiBold(ctx));
            loadBtn.setGravity(Gravity.CENTER);
            loadBtn.setMinHeight(dpx(34));
            loadBtn.setBackground(TelemetryViews.sealButton(ctx, TelemetryViews.CUT_SEGMENT));
            loadBtn.setPadding(dpx(16), dpx(6), dpx(16), dpx(6));
            loadBtn.setEnabled(!blocked);
            loadBtn.setFocusable(!blocked);
            loadBtn.setOnClickListener(v -> {
                dialog.dismiss();
                cb.onSelectModel(f);
            });
            LinearLayout.LayoutParams llp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            llp.rightMargin = dpx(6);
            top.addView(loadBtn, llp);
        }

        // Delete trash button (44dp target)
        TextView delBtn = new TextView(ctx);
        delBtn.setText("⌫");
        delBtn.setTextColor(TelemetryViews.INK3);
        delBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f);
        delBtn.setGravity(Gravity.CENTER);
        delBtn.setMinWidth(dpx(40));
        delBtn.setMinHeight(dpx(40));
        delBtn.setBackground(TelemetryViews.interactiveCut(ctx, TelemetryViews.CUT_CHIP, 0, TelemetryViews.LINE, 0, 0));
        delBtn.setFocusable(true);
        delBtn.setOnClickListener(v -> showDeleteConfirmDialog(f, drafter, isLoaded));
        top.addView(delBtn);
        card.addView(top);

        // Meta line: filename / size in GiB
        TextView meta = new TextView(ctx);
        meta.setText(extractMetaLine(f.getName(), f.length()));
        meta.setTextColor(TelemetryViews.INK3);
        meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        meta.setTypeface(HakoFonts.mono(ctx));
        LinearLayout.LayoutParams mlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        mlp.topMargin = dpx(4);
        card.addView(meta, mlp);

        // Tags row: Drafter tag first, then Fit tag (cut 5, height 24dp, on `line`)
        LinearLayout tags = new LinearLayout(ctx);
        tags.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tlp.topMargin = dpx(10);

        if (drafter != null) {
            String dLow = drafter.getName().toLowerCase(Locale.US);
            String dKind = dLow.contains("dspark") ? "DSpark" : "DFlash-2";
            tags.addView(makeTag("+ " + dKind + " " + TelemetryViews.formatSize(drafter.length()), TelemetryViews.INK2));
        }
        tags.addView(makeTag(fit.toLowerCase(Locale.US), fitCol));
        card.addView(tags, tlp);

        return card;
    }

    private TextView makeTag(String text, int color) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextColor(color);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        tv.setTypeface(HakoFonts.mono(ctx));
        tv.setGravity(Gravity.CENTER_VERTICAL);
        tv.setMinHeight(dpx(24));
        tv.setBackground(TelemetryViews.cut(ctx, TelemetryViews.CUT_TAG, TelemetryViews.LINE, 0));
        tv.setPadding(dpx(9), dpx(3), dpx(9), dpx(3));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.rightMargin = dpx(8);
        tv.setLayoutParams(lp);
        return tv;
    }

    /** Renders all 5 Download card states pixel-accurate to Screen 08. */
    private void rebuildDownloadCardInto(LinearLayout host) {
        host.removeAllViews();
        DownloadUiState st = cb.getDownloadUiState();
        if (st == null || st.state == DlVisualState.NONE) return;

        int bgColor = TelemetryViews.WELL;
        int barColor = TelemetryViews.SEAL;
        if (st.state == DlVisualState.PAUSED) barColor = TelemetryViews.WARN;
        else if (st.state == DlVisualState.FAILED) { bgColor = TelemetryViews.ERR_BG; barColor = TelemetryViews.ERR; }
        else if (st.state == DlVisualState.INSUFFICIENT_STORAGE) { bgColor = TelemetryViews.WARN_BG; barColor = TelemetryViews.WARN; }

        LinearLayout card = new LinearLayout(ctx);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(TelemetryViews.cut(ctx, TelemetryViews.CUT_CARD, bgColor, 0));
        card.setPadding(dpx(16), dpx(14), dpx(12), dpx(14));
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        clp.bottomMargin = dpx(12);
        card.setLayoutParams(clp);

        String titleText = (st.displayName != null && !st.displayName.isEmpty())
            ? st.displayName : prettyModelName(st.fileName);

        LinearLayout top = new LinearLayout(ctx);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);

        TextView name = new TextView(ctx);
        name.setText(titleText);
        name.setTextColor(TelemetryViews.INK);
        name.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f);
        name.setTypeface(HakoFonts.sansSemiBold(ctx));
        name.setSingleLine(true);
        name.setEllipsize(TextUtils.TruncateAt.END);
        top.addView(name, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        if (st.state == DlVisualState.IN_PROGRESS) {
            top.addView(makeIconAction("‖", TelemetryViews.INK2, v -> cb.onPauseDownload()));
            top.addView(makeIconAction("×", TelemetryViews.INK2, v -> cb.onCancelDownload()));
        } else if (st.state == DlVisualState.PAUSED) {
            top.addView(makeIconAction("▷", TelemetryViews.INK2, v -> cb.onResumeDownload()));
            top.addView(makeIconAction("×", TelemetryViews.INK2, v -> cb.onCancelDownload()));
        } else if (st.state == DlVisualState.FINISHED) {
            if (st.completedFile != null && st.completedFile.exists()
                && !st.fileName.toLowerCase(Locale.US).startsWith("dspark")
                && !st.fileName.toLowerCase(Locale.US).startsWith("dflash")) {
                TextView loadBtn = new TextView(ctx);
                loadBtn.setText("Load");
                loadBtn.setTextColor(TelemetryViews.ON_SEAL);
                loadBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
                loadBtn.setTypeface(HakoFonts.sansSemiBold(ctx));
                loadBtn.setGravity(Gravity.CENTER);
                loadBtn.setMinHeight(dpx(34));
                loadBtn.setBackground(TelemetryViews.sealButton(ctx, TelemetryViews.CUT_SEGMENT));
                loadBtn.setPadding(dpx(16), dpx(6), dpx(16), dpx(6));
                loadBtn.setFocusable(true);
                loadBtn.setOnClickListener(v -> {
                    dialog.dismiss();
                    cb.onSelectModel(st.completedFile);
                });
                top.addView(loadBtn);
            }
        } else if (st.state == DlVisualState.FAILED) {
            TextView retry = new TextView(ctx);
            retry.setText("↺ Retry");
            retry.setTextColor(TelemetryViews.INK);
            retry.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
            retry.setTypeface(HakoFonts.sansMedium(ctx));
            retry.setPadding(dpx(10), dpx(8), dpx(10), dpx(8));
            retry.setBackground(TelemetryViews.interactiveCut(ctx, TelemetryViews.CUT_CHIP, 0, TelemetryViews.LINE, 0, 0));
            retry.setFocusable(true);
            retry.setOnClickListener(v -> cb.onRetryDownload());
            top.addView(retry);
            top.addView(makeIconAction("×", TelemetryViews.INK2, v -> cb.onCancelDownload()));
        } else if (st.state == DlVisualState.INSUFFICIENT_STORAGE) {
            top.addView(makeTag("no space", TelemetryViews.WARN));
        }
        card.addView(top);

        // Progress bar for In Progress / Paused / Failed
        float frac = st.total > 0 ? (float) ((double) st.downloaded / (double) st.total) : 0f;
        if (st.state == DlVisualState.IN_PROGRESS || st.state == DlVisualState.PAUSED || st.state == DlVisualState.FAILED) {
            TelemetryViews.MeterBarView bar = new TelemetryViews.MeterBarView(ctx);
            bar.setValue(frac, barColor);
            LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dpx(2));
            blp.topMargin = dpx(10);
            blp.bottomMargin = dpx(10);
            card.addView(bar, blp);
        }

        // State-specific details matching Screen 08
        if (st.state == DlVisualState.IN_PROGRESS) {
            LinearLayout sub = new LinearLayout(ctx);
            sub.setOrientation(LinearLayout.HORIZONTAL);
            TextView l = new TextView(ctx);
            l.setText(st.total > 0
                ? String.format(Locale.US, "%s of %s", TelemetryViews.formatSize(st.downloaded), TelemetryViews.formatSize(st.total))
                : TelemetryViews.formatSize(st.downloaded));
            l.setTextColor(TelemetryViews.INK3);
            l.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            l.setTypeface(HakoFonts.mono(ctx));
            sub.addView(l, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            TextView r = new TextView(ctx);
            String eta = "";
            if (st.mbPerSec > 0.1 && st.total > st.downloaded) {
                double secLeft = (st.total - st.downloaded) / (st.mbPerSec * 1048576.0);
                eta = secLeft >= 60 ? String.format(Locale.US, " · %.0f min left", secLeft / 60.0)
                    : String.format(Locale.US, " · %.0f s left", secLeft);
            }
            r.setText(String.format(Locale.US, "%.1f MB/s%s", st.mbPerSec, eta));
            r.setTextColor(TelemetryViews.INK3);
            r.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            r.setTypeface(HakoFonts.mono(ctx));
            sub.addView(r);
            card.addView(sub);
        } else if (st.state == DlVisualState.PAUSED) {
            LinearLayout sub = new LinearLayout(ctx);
            sub.setOrientation(LinearLayout.HORIZONTAL);
            TextView l = new TextView(ctx);
            l.setText("paused");
            l.setTextColor(TelemetryViews.WARN);
            l.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            l.setTypeface(HakoFonts.monoMedium(ctx));
            sub.addView(l, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            TextView r = new TextView(ctx);
            r.setText(String.format(Locale.US, "%s of %s kept",
                TelemetryViews.formatSize(st.downloaded), TelemetryViews.formatSize(Math.max(st.total, st.downloaded))));
            r.setTextColor(TelemetryViews.INK3);
            r.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            r.setTypeface(HakoFonts.mono(ctx));
            sub.addView(r);
            card.addView(sub);
        } else if (st.state == DlVisualState.FINISHED) {
            TextView meta = new TextView(ctx);
            meta.setText(extractMetaLine(st.fileName, st.total));
            meta.setTextColor(TelemetryViews.INK3);
            meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            meta.setTypeface(HakoFonts.mono(ctx));
            LinearLayout.LayoutParams mlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            mlp.topMargin = dpx(4);
            card.addView(meta, mlp);

            LinearLayout tags = new LinearLayout(ctx);
            tags.setOrientation(LinearLayout.HORIZONTAL);
            LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            tlp.topMargin = dpx(10);
            tags.addView(makeTag("downloaded", TelemetryViews.LIVE));
            String fit = classifyFit(st.total);
            tags.addView(makeTag(fit.toLowerCase(Locale.US), fitColor(fit)));
            card.addView(tags, tlp);
        } else if (st.state == DlVisualState.FAILED) {
            TextView f1 = new TextView(ctx);
            f1.setText(String.format(Locale.US, "failed · %s kept", TelemetryViews.formatSize(st.downloaded)));
            f1.setTextColor(TelemetryViews.ERR);
            f1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            f1.setTypeface(HakoFonts.monoMedium(ctx));
            card.addView(f1);

            TextView f2 = new TextView(ctx);
            f2.setText(st.errorMsg != null && !st.errorMsg.isEmpty() ? st.errorMsg : "Transfer interrupted");
            f2.setTextColor(TelemetryViews.INK2);
            f2.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            f2.setTypeface(HakoFonts.mono(ctx));
            LinearLayout.LayoutParams f2lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            f2lp.topMargin = dpx(4);
            card.addView(f2, f2lp);
        } else if (st.state == DlVisualState.INSUFFICIENT_STORAGE) {
            TextView ns = new TextView(ctx);
            ns.setText(st.errorMsg);
            ns.setTextColor(TelemetryViews.INK2);
            ns.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            ns.setTypeface(HakoFonts.mono(ctx));
            LinearLayout.LayoutParams nslp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            nslp.topMargin = dpx(8);
            card.addView(ns, nslp);

            TextView freeBtn = new TextView(ctx);
            freeBtn.setText("Free up space");
            freeBtn.setTextColor(TelemetryViews.INK);
            freeBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            freeBtn.setTypeface(HakoFonts.sansMedium(ctx));
            freeBtn.setGravity(Gravity.CENTER);
            freeBtn.setMinHeight(dpx(40));
            freeBtn.setBackground(TelemetryViews.outlineButton(ctx, TelemetryViews.CUT_BUTTON, TelemetryViews.INK2));
            freeBtn.setPadding(dpx(16), dpx(8), dpx(16), dpx(8));
            freeBtn.setFocusable(true);
            freeBtn.setOnClickListener(v -> scroll.smoothScrollTo(0, 0));
            LinearLayout.LayoutParams flp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            flp.topMargin = dpx(12);
            card.addView(freeBtn, flp);
        }

        host.addView(card);
    }

    private TextView makeIconAction(String glyph, int color, View.OnClickListener click) {
        TextView tv = new TextView(ctx);
        tv.setText(glyph);
        tv.setTextColor(color);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f);
        tv.setGravity(Gravity.CENTER);
        tv.setMinWidth(dpx(40));
        tv.setMinHeight(dpx(40));
        tv.setBackground(TelemetryViews.interactiveCut(ctx, TelemetryViews.CUT_CHIP, 0, TelemetryViews.LINE, 0, 0));
        tv.setFocusable(true);
        tv.setOnClickListener(click);
        return tv;
    }

    private View buildCatalogCard(String[] item) {
        long bytes = 0L;
        try { bytes = Long.parseLong(item[4]); } catch (Throwable ignored) {}
        String fit = classifyFit(bytes);

        LinearLayout card = new LinearLayout(ctx);
        card.setOrientation(LinearLayout.HORIZONTAL);
        card.setGravity(Gravity.CENTER_VERTICAL);
        card.setBackground(TelemetryViews.interactiveCut(
            ctx, TelemetryViews.CUT_CARD, TelemetryViews.WELL, TelemetryViews.LINE, 0, TelemetryViews.WELL
        ));
        card.setPadding(dpx(16), dpx(14), dpx(12), dpx(14));
        card.setFocusable(true);
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        clp.bottomMargin = dpx(10);
        card.setLayoutParams(clp);

        LinearLayout col = new LinearLayout(ctx);
        col.setOrientation(LinearLayout.VERTICAL);

        TextView t = new TextView(ctx);
        t.setText(item[0]);
        t.setTextColor(TelemetryViews.INK);
        t.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        t.setTypeface(HakoFonts.sansSemiBold(ctx));
        col.addView(t);

        TextView sub = new TextView(ctx);
        sub.setText(String.format(Locale.US, "%s · %s · %s",
            item[1], TelemetryViews.formatSize(bytes), fit.toLowerCase(Locale.US)));
        sub.setTextColor(TelemetryViews.INK3);
        sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        sub.setTypeface(HakoFonts.mono(ctx));
        LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        slp.topMargin = dpx(3);
        col.addView(sub, slp);

        card.addView(col, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView getBtn = new TextView(ctx);
        getBtn.setText("↓  Get");
        getBtn.setTextColor(TelemetryViews.INK);
        getBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        getBtn.setTypeface(HakoFonts.sansSemiBold(ctx));
        getBtn.setPadding(dpx(10), dpx(8), dpx(6), dpx(8));
        card.addView(getBtn);

        final long expectedBytes = bytes;
        card.setOnClickListener(v -> {
            cb.onStartDownload(item[0], item[1], item[2], item[3], expectedBytes);
            refreshDownloadCard();
        });
        return card;
    }

    /** Dashed custom .gguf URL input matching Screen 07 bottom. */
    private View buildCustomUrlBox() {
        LinearLayout box = new LinearLayout(ctx);
        box.setOrientation(LinearLayout.HORIZONTAL);
        box.setGravity(Gravity.CENTER_VERTICAL);
        box.setBackground(new TelemetryViews.CutRectDrawable(ctx, 0f, 0, TelemetryViews.LINE, 1f, true));
        box.setPadding(dpx(14), dpx(8), dpx(10), dpx(8));
        LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        blp.topMargin = dpx(4);
        blp.bottomMargin = dpx(8);
        box.setLayoutParams(blp);

        EditText urlIn = new EditText(ctx);
        urlIn.setHint("Paste a .gguf link from Hugging Face");
        urlIn.setHintTextColor(TelemetryViews.INK3);
        urlIn.setTextColor(TelemetryViews.INK);
        urlIn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        urlIn.setTypeface(HakoFonts.sans(ctx));
        urlIn.setBackgroundColor(Color.TRANSPARENT);
        urlIn.setSingleLine(true);
        urlIn.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        box.addView(urlIn, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView pull = new TextView(ctx);
        pull.setText("Get");
        pull.setTextColor(TelemetryViews.SEAL);
        pull.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        pull.setTypeface(HakoFonts.sansSemiBold(ctx));
        pull.setPadding(dpx(10), dpx(8), dpx(8), dpx(8));
        pull.setFocusable(true);
        pull.setOnClickListener(v -> {
            String u = urlIn.getText().toString().trim();
            if (!u.startsWith("http://") && !u.startsWith("https://")) {
                Toast.makeText(ctx, "Paste a valid http(s):// .gguf link", Toast.LENGTH_SHORT).show();
                return;
            }
            String fn = u.substring(u.lastIndexOf('/') + 1);
            int q = fn.indexOf('?');
            if (q >= 0) fn = fn.substring(0, q);
            if (!fn.toLowerCase(Locale.US).endsWith(".gguf")) fn = fn + ".gguf";
            cb.onStartDownload(prettyModelName(fn), "GGUF", fn, u, 0L);
            urlIn.setText("");
            refreshDownloadCard();
        });
        box.addView(pull);
        return box;
    }

    /** Screen 09 Delete Confirmation dialog (348dp, cut-14, #8B909B outline, dynamic total GiB on Delete CTA). */
    private void showDeleteConfirmDialog(File modelFile, File companionDrafter, boolean isLoaded) {
        Dialog confirm = new Dialog(ctx);
        confirm.requestWindowFeature(Window.FEATURE_NO_TITLE);

        LinearLayout box = new LinearLayout(ctx);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(TelemetryViews.cut(ctx, TelemetryViews.CUT_DIALOG, TelemetryViews.SHEET, TelemetryViews.INK3));
        box.setPadding(dpx(22), dpx(20), dpx(22), dpx(20));

        TextView hdr = new TextView(ctx);
        hdr.setText("Delete " + prettyModelName(modelFile.getName()) + "?");
        hdr.setTextColor(TelemetryViews.INK);
        hdr.setTextSize(TypedValue.COMPLEX_UNIT_SP, 19f);
        hdr.setTypeface(HakoFonts.sansSemiBold(ctx));
        box.addView(hdr);

        String bodyStr = "This frees " + TelemetryViews.formatSize(modelFile.length()) + ". "
            + (isLoaded ? "It is loaded now, so it will be unloaded first. " : "")
            + "You can pull it again from Hugging Face.";
        TextView detail = new TextView(ctx);
        detail.setText(bodyStr);
        detail.setTextColor(TelemetryViews.INK2);
        detail.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        detail.setTypeface(HakoFonts.sans(ctx));
        detail.setLineSpacing(TelemetryViews.dp(ctx, 4f), 1.0f);
        LinearLayout.LayoutParams dlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        dlp.topMargin = dpx(10);
        box.addView(detail, dlp);

        final CheckBox drafterCb;
        final TextView delBtn = new TextView(ctx);

        if (companionDrafter != null) {
            LinearLayout cbRow = new LinearLayout(ctx);
            cbRow.setOrientation(LinearLayout.HORIZONTAL);
            cbRow.setGravity(Gravity.CENTER_VERTICAL);
            cbRow.setBackground(TelemetryViews.cut(ctx, TelemetryViews.CUT_CARD, TelemetryViews.WELL, 0));
            cbRow.setPadding(dpx(10), dpx(10), dpx(12), dpx(10));
            LinearLayout.LayoutParams cblp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            cblp.topMargin = dpx(14);

            String dKind = companionDrafter.getName().toLowerCase(Locale.US).contains("dspark") ? "DSpark" : "DFlash-2";
            drafterCb = new CheckBox(ctx);
            drafterCb.setChecked(true);
            drafterCb.setText("Also delete its drafter, " + dKind);
            drafterCb.setTextColor(TelemetryViews.INK);
            drafterCb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            drafterCb.setTypeface(HakoFonts.sans(ctx));
            cbRow.addView(drafterCb, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            TextView dSz = new TextView(ctx);
            dSz.setText(TelemetryViews.formatSize(companionDrafter.length()));
            dSz.setTextColor(TelemetryViews.INK3);
            dSz.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            dSz.setTypeface(HakoFonts.mono(ctx));
            cbRow.addView(dSz);
            box.addView(cbRow, cblp);

            drafterCb.setOnCheckedChangeListener((b, checked) -> {
                long total = modelFile.length() + (checked ? companionDrafter.length() : 0L);
                delBtn.setText("Delete " + TelemetryViews.formatSize(total));
            });
        } else {
            drafterCb = null;
        }

        LinearLayout btns = new LinearLayout(ctx);
        btns.setOrientation(LinearLayout.HORIZONTAL);
        btns.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        blp.topMargin = dpx(18);

        TextView cancel = new TextView(ctx);
        cancel.setText("Cancel");
        cancel.setTextColor(TelemetryViews.INK);
        cancel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        cancel.setTypeface(HakoFonts.sansSemiBold(ctx));
        cancel.setMinHeight(dpx(44));
        cancel.setGravity(Gravity.CENTER);
        cancel.setPadding(dpx(12), dpx(8), dpx(12), dpx(8));
        cancel.setBackground(TelemetryViews.interactiveCut(ctx, TelemetryViews.CUT_BUTTON, 0, TelemetryViews.WELL, 0, 0));
        cancel.setFocusable(true);
        cancel.setOnClickListener(v -> confirm.dismiss());
        btns.addView(cancel);

        View sp = new View(ctx);
        btns.addView(sp, new LinearLayout.LayoutParams(0, 1, 1f));

        long initTotal = modelFile.length() + (companionDrafter != null ? companionDrafter.length() : 0L);
        delBtn.setText("Delete " + TelemetryViews.formatSize(initTotal));
        delBtn.setTextColor(TelemetryViews.ON_SEAL);
        delBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        delBtn.setTypeface(HakoFonts.sansSemiBold(ctx));
        delBtn.setMinHeight(dpx(44));
        delBtn.setGravity(Gravity.CENTER);
        delBtn.setBackground(TelemetryViews.sealButton(ctx, TelemetryViews.CUT_BUTTON));
        delBtn.setPadding(dpx(18), dpx(10), dpx(18), dpx(10));
        delBtn.setFocusable(true);
        delBtn.setOnClickListener(v -> {
            confirm.dismiss();
            boolean alsoDrafter = drafterCb != null && drafterCb.isChecked();
            cb.onDeleteModel(modelFile, alsoDrafter);
            renderContent();
        });
        btns.addView(delBtn);
        box.addView(btns, blp);

        int screenW = ctx.getResources().getDisplayMetrics().widthPixels;
        int wPx = Math.min(screenW - dpx(32), dpx(348));
        confirm.setContentView(box, new ViewGroup.LayoutParams(wPx, ViewGroup.LayoutParams.WRAP_CONTENT));
        Window w = confirm.getWindow();
        if (w != null) {
            w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            w.setLayout(wPx, ViewGroup.LayoutParams.WRAP_CONTENT);
            w.clearFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND);
            w.addFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND);
            w.setDimAmount(0.72f);
        }
        confirm.show();
    }

    public static String prettyModelName(String fileName) {
        if (fileName == null) return "Model";
        String low = fileName.toLowerCase(Locale.US);
        if (low.contains("minicpm5")) return "MiniCPM5 15B";
        if (low.contains("lfm2.5-8b-a1b")) return "LFM2.5 8B A1B";
        if (low.contains("lfm2-8b-a1b")) return "LFM2 8B A1B";
        if (low.contains("lfm2-24b-a2b")) return "LFM2 24B A2B";
        if (low.contains("lfm3-1.7b") || low.contains("lfm3")) return "LFM3 1.7B";
        if (low.contains("qwen3-4b") && low.contains("2507")) return "Qwen3 4B Instruct 2507";
        if (low.contains("inkling-2-mini")) return "Inkling 2 Mini";
        if (low.contains("muse-glimmer-1.5-30b")) return "Muse Glimmer 1.5 30B";
        if (low.contains("qwen3-4b")) return "Qwen3 4B Instruct";
        if (low.contains("smollm2-135m")) return "SmolLM2 135M Instruct";
        return fileName.replace(".gguf", "").replace('-', ' ');
    }

    private static String extractMetaLine(String fileName, long bytes) {
        String low = fileName.toLowerCase(Locale.US);
        String tag = "GGUF";
        if (low.contains("minicpm5") && low.contains("q4_k_m")) tag = "MoE 15B-A2.5B · Q4_K_M";
        else if ((low.contains("lfm2.5-8b-a1b") || low.contains("lfm2-8b-a1b")) && low.contains("q4_0")) tag = "MoE 8B-A1B · Q4_0";
        else if ((low.contains("lfm2.5-8b-a1b") || low.contains("lfm2-8b-a1b")) && low.contains("q4_k_m")) tag = "MoE 8B-A1B · Q4_K_M";
        else if (low.contains("lfm3") && low.contains("qad") && low.contains("q4_0")) tag = "Hybrid Conv+Attn · QAD Q4_0";
        else if (low.contains("qwen3-4b") && low.contains("2507") && low.contains("q4_k_m")) tag = "Non-Thinking · Q4_K_M";
        else if (low.contains("gsq-rco") && low.contains("iq2_s")) tag = "GSQ-RCO · IQ2_S";
        else if (low.contains("iq2_m")) tag = "IQ2_M";
        else if (low.contains("q4_k_m")) tag = "Q4_K_M";
        else if (low.contains("q4_0")) tag = "Q4_0";
        else if (low.contains("iq4_xs")) tag = "IQ4_XS";
        else if (low.contains("q8_0")) tag = "Q8_0";
        return tag + " · " + TelemetryViews.formatSize(bytes);
    }

    private String classifyFit(long bytes) {
        try {
            JSONObject o = new JSONObject(PocketNative.nativeClassifyFit(bytes));
            return o.optString("fit_label", "Good Fit");
        } catch (Throwable ignored) {
            return "Good Fit";
        }
    }

    private static int fitColor(String label) {
        if ("Fast Fit".equalsIgnoreCase(label) || "Good Fit".equalsIgnoreCase(label)) return TelemetryViews.LIVE;
        if ("Tight".equalsIgnoreCase(label)) return TelemetryViews.WARN;
        return TelemetryViews.ERR;
    }

    private int dpx(float v) {
        return TelemetryViews.dpx(ctx, v);
    }
}
