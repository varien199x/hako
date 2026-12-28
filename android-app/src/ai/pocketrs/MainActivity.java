package ai.pocketrs;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.res.Configuration;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.StatFs;
import android.text.Editable;
import android.text.InputType;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.text.style.ForegroundColorSpan;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Hako v0.5 — Sumi x Sigil pure Android View/Canvas UI (Screens 01-19):
 * - `#070708` Sumi ground, `#F2503F` vermilion seal actions, `#9DB4E0` live telemetry
 * - 45-degree chamfered corners (`CutRectDrawable`), Spark mark, Cybersigil divider & spine watermark
 * - Instrument Sans VF + IBM Plex Mono (117.4 KB total), binary GiB/MB units
 * - Real chunk-by-chunk prefill progress, saved local chats, full Markdown, responsive 720dp column
 */
public class MainActivity extends Activity {
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService engineExec = Executors.newSingleThreadExecutor();
    private final DownloadManager downloadManager = new DownloadManager();
    private final ModelSheetDialog.DownloadUiState dlUiState = new ModelSheetDialog.DownloadUiState();
    private final AtomicBoolean generating = new AtomicBoolean(false);
    private final List<String[]> history = new ArrayList<>();

    private ChatStore chatStore;
    private ChatStore.Thread activeThread;

    // Live telemetry history
    private final float[] tpsHistory = new float[64];
    private int tpsHistoryCount = 0;
    private double lastDecodeTps = 0.0;
    private double lastTtftSec = 0.0;
    private double lastAvgStep = 1.0;

    // ForegroundService binding
    private InferenceService inferenceService = null;
    private boolean serviceBound = false;
    private int pendingWorkCount = 0;
    private String pendingWorkTitle = null;
    private String pendingWorkStatus = null;
    private final ServiceConnection serviceConn = new ServiceConnection() {
        @Override
        public void onServiceConnected(ComponentName name, IBinder binder) {
            if (binder instanceof InferenceService.LocalBinder) {
                inferenceService = ((InferenceService.LocalBinder) binder).getService();
                serviceBound = true;
                int pending;
                String title;
                String status;
                synchronized (MainActivity.this) {
                    pending = pendingWorkCount;
                    title = pendingWorkTitle;
                    status = pendingWorkStatus;
                    pendingWorkCount = 0;
                }
                for (int i = 0; i < pending; i++) {
                    inferenceService.beginWork(title, status);
                }
            }
        }
        @Override
        public void onServiceDisconnected(ComponentName name) {
            inferenceService = null;
            serviceBound = false;
        }
    };

    private synchronized void beginForegroundWork(String title, String status) {
        if (inferenceService != null) inferenceService.beginWork(title, status);
        else { pendingWorkCount++; pendingWorkTitle = title; pendingWorkStatus = status; }
    }

    private synchronized void updateForegroundProgress(String title, String status, int perMille) {
        if (inferenceService != null) inferenceService.updateProgress(title, status, perMille);
        else if (pendingWorkCount > 0) { pendingWorkTitle = title; pendingWorkStatus = status; }
    }

    private synchronized void endForegroundWork() {
        if (inferenceService != null) inferenceService.endWork();
        else if (pendingWorkCount > 0) pendingWorkCount--;
    }

    // Native engine state
    private long engineHandle = 0L;
    private String loadedModelPath = null;
    private String loadedModelName = "No model";
    private String loadedArch = "";
    private String loadedQuant = "";
    private long loadedSizeBytes = 0L;
    private double loadedMmapMs = 0.0;
    private int loadedMaxCtx = 1024;
    private int loadedKvUsed = 0;
    private double loadedKvMb = 0.0;
    private String loadedKvQuant = "Q8_0";
    private String loadedFitLabel = "Good Fit";
    private String attachedDrafterMode = null;
    private String attachedDrafterName = null;
    private boolean vulkanActive = false;

    // Device telemetry (binary GiB)
    private String deviceSimd = "SIMD";
    private int deviceCores = 4;
    private int recommendedThreads = 4;
    private int activeThreads = 4;
    private double deviceTotalRamGiB = 0.0;
    private double deviceAvailRamGiB = 0.0;

    // User runtime controls
    private float temperature = 0.2f;
    private int maxTokens = 256;
    private int specBlockSetting = -1; // -1=Auto, 0=Off
    private String systemPrompt = InspectorSheetDialog.DEFAULT_SYSTEM_PROMPT;

    // Top bar & persistent chrome
    private TextView modelNameTv;
    private TelemetryViews.DiamondView statusDiamond;
    private TextView statusValTv;
    private TextView statusUnitTv;
    private TextView logsBtn;
    private LinearLayout mappingBanner;
    private TextView mappingBannerTv;
    private TelemetryViews.MeterBarView mappingBannerBar;

    // Feed & composer
    private ScrollView chatScroll;
    private LinearLayout chatContainer;
    private TextView jumpLatestBtn;
    private LinearLayout composerCol;
    private TelemetryViews.MeterBarView ctxMeter;
    private TextView ctxCountTv;
    private TextView composerRightTv;
    private EditText promptInput;
    private TextView sendBtn;

    private ModelSheetDialog activeModelSheet = null;
    private long lastDlNotifMs = 0L;

    private int dpx(float v) { return TelemetryViews.dpx(this, v); }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        HakoFonts.init(this);
        chatStore = new ChatStore(this);
        activeThread = chatStore.createNew("");

        Window w = getWindow();
        w.addFlags(WindowManager.LayoutParams.FLAG_DRAWS_SYSTEM_BAR_BACKGROUNDS
                 | WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        w.setStatusBarColor(TelemetryViews.BG);
        w.setNavigationBarColor(TelemetryViews.BG);

        buildUi();
        applyResponsiveLayout();
        bindInferenceService();
        detectHardware();
        handleStartupIntent(getIntent());
    }

    @Override
    public void onConfigurationChanged(Configuration newConfig) {
        super.onConfigurationChanged(newConfig);
        applyResponsiveLayout();
    }

    private void applyResponsiveLayout() {
        int screenW = getResources().getDisplayMetrics().widthPixels;
        boolean landscape = getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE;
        int colW = Math.min(screenW, dpx(720));
        int sidePad = landscape ? dpx(36) : dpx(20);

        if (chatContainer != null) {
            ViewGroup.LayoutParams lp = chatContainer.getLayoutParams();
            if (lp instanceof FrameLayout.LayoutParams) {
                lp.width = colW;
                ((FrameLayout.LayoutParams) lp).gravity = Gravity.CENTER_HORIZONTAL;
                chatContainer.setLayoutParams(lp);
            }
            chatContainer.setPadding(sidePad, dpx(12), sidePad, dpx(20));
        }
        if (composerCol != null) {
            ViewGroup.LayoutParams lp = composerCol.getLayoutParams();
            lp.width = colW;
            composerCol.setLayoutParams(lp);
            composerCol.setPadding(sidePad, dpx(8), sidePad, dpx(14));
        }

        // Font scale >= 1.15x rules (ANATOMY.md / tokens.json)
        boolean largeFont = TelemetryViews.fontScale(this) >= 1.15f;
        if (modelNameTv != null) {
            modelNameTv.setMaxWidth(Math.max(dpx(110), screenW - dpx(largeFont ? 210 : 250)));
        }
        if (statusUnitTv != null) {
            statusUnitTv.setVisibility(largeFont ? View.GONE : View.VISIBLE);
        }
        if (logsBtn != null) {
            logsBtn.setText(largeFont ? "≡" : "Logs");
        }
        if (composerRightTv != null) {
            composerRightTv.setVisibility(largeFont ? View.GONE : View.VISIBLE);
        }
    }

    private void bindInferenceService() {
        try {
            Intent svc = new Intent(this, InferenceService.class);
            startService(svc);
            bindService(svc, serviceConn, Context.BIND_AUTO_CREATE);
        } catch (Throwable ignored) {}
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (chatStore != null && activeThread != null && !activeThread.turns.isEmpty()) {
            chatStore.save(activeThread);
        }
        downloadManager.shutdown();
        if (serviceBound) {
            try { unbindService(serviceConn); } catch (Throwable ignored) {}
            serviceBound = false;
        }
        final long h = engineHandle;
        engineHandle = 0L;
        if (h != 0L) {
            PocketNative.nativeCancel(h);
            engineExec.execute(() -> PocketNative.nativeFree(h));
        }
        engineExec.shutdown();
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(TelemetryViews.BG);
        root.setFitsSystemWindows(true);
        root.setLayoutParams(new ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        // --- Top Bar (56dp, full width per ANATOMY.md) ---
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setMinimumHeight(dpx(56));
        topBar.setPadding(dpx(16), dpx(6), dpx(14), dpx(6));

        // Vermilion Spark 28dp mark
        TelemetryViews.SparkMarkView spark = new TelemetryViews.SparkMarkView(this);
        LinearLayout.LayoutParams spLp = new LinearLayout.LayoutParams(dpx(28), dpx(28));
        spLp.rightMargin = dpx(10);
        topBar.addView(spark, spLp);

        // Model switcher (`Inkling 2 Mini ⌄`, opens Models) wrapped in a start-aligned flex slot so `⌄` hugs the title
        LinearLayout modelSlot = new LinearLayout(this);
        modelSlot.setOrientation(LinearLayout.HORIZONTAL);
        modelSlot.setGravity(Gravity.CENTER_VERTICAL | Gravity.START);

        LinearLayout modelTrigger = new LinearLayout(this);
        modelTrigger.setOrientation(LinearLayout.HORIZONTAL);
        modelTrigger.setGravity(Gravity.CENTER_VERTICAL);
        modelTrigger.setMinimumHeight(dpx(44));
        modelTrigger.setBackground(TelemetryViews.interactiveCut(this, TelemetryViews.CUT_CHIP, 0, TelemetryViews.WELL, 0, 0));
        modelTrigger.setPadding(dpx(4), dpx(4), dpx(8), dpx(4));
        modelTrigger.setFocusable(true);
        modelTrigger.setOnClickListener(v -> openModelSheet(false));

        modelNameTv = new TextView(this);
        modelNameTv.setText("No model");
        modelNameTv.setTextColor(TelemetryViews.INK);
        modelNameTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f);
        modelNameTv.setTypeface(HakoFonts.sansSemiBold(this));
        modelNameTv.setSingleLine(true);
        modelNameTv.setEllipsize(TextUtils.TruncateAt.END);
        modelTrigger.addView(modelNameTv, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        TextView chev = new TextView(this);
        chev.setText(" ⌄");
        chev.setTextColor(TelemetryViews.INK3);
        chev.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        modelTrigger.addView(chev, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        modelSlot.addView(modelTrigger, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        LinearLayout.LayoutParams mtLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        mtLp.rightMargin = dpx(6);
        topBar.addView(modelSlot, mtLp);

        // Status indicator (7dp diamond + mono value + mono unit; opens Engine)
        LinearLayout statusTrigger = new LinearLayout(this);
        statusTrigger.setOrientation(LinearLayout.HORIZONTAL);
        statusTrigger.setGravity(Gravity.CENTER_VERTICAL);
        statusTrigger.setMinimumHeight(dpx(44));
        statusTrigger.setBackground(TelemetryViews.interactiveCut(this, TelemetryViews.CUT_CHIP, 0, TelemetryViews.WELL, 0, 0));
        statusTrigger.setPadding(dpx(6), dpx(4), dpx(8), dpx(4));
        statusTrigger.setFocusable(true);
        statusTrigger.setOnClickListener(v -> openInspectorSheet());

        statusDiamond = new TelemetryViews.DiamondView(this, TelemetryViews.INK3);
        LinearLayout.LayoutParams dlp = new LinearLayout.LayoutParams(dpx(7), dpx(7));
        dlp.rightMargin = dpx(6);
        statusTrigger.addView(statusDiamond, dlp);

        statusValTv = new TextView(this);
        statusValTv.setText("no model");
        statusValTv.setTextColor(TelemetryViews.INK3);
        statusValTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        statusValTv.setTypeface(HakoFonts.monoMedium(this));
        statusTrigger.addView(statusValTv);

        statusUnitTv = new TextView(this);
        statusUnitTv.setText("");
        statusUnitTv.setTextColor(TelemetryViews.INK3);
        statusUnitTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        statusUnitTv.setTypeface(HakoFonts.mono(this));
        LinearLayout.LayoutParams ulp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        ulp.leftMargin = dpx(4);
        statusTrigger.addView(statusUnitTv, ulp);

        LinearLayout.LayoutParams stLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        stLp.rightMargin = dpx(6);
        topBar.addView(statusTrigger, stLp);

        // Outlined cut-6 `Logs` chip (30dp visual inside 44dp touch area)
        logsBtn = new TextView(this);
        logsBtn.setText("Logs");
        logsBtn.setTextColor(TelemetryViews.INK);
        logsBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        logsBtn.setTypeface(HakoFonts.sansMedium(this));
        logsBtn.setGravity(Gravity.CENTER);
        logsBtn.setMinHeight(dpx(32));
        logsBtn.setMinWidth(dpx(44));
        logsBtn.setBackground(TelemetryViews.outlineButton(this, TelemetryViews.CUT_CHIP, TelemetryViews.INK3));
        logsBtn.setPadding(dpx(12), dpx(5), dpx(12), dpx(5));
        logsBtn.setFocusable(true);
        logsBtn.setOnClickListener(v -> openHistorySheet());
        topBar.addView(logsBtn);
        root.addView(topBar);

        // Cybersigil hairline divider (28dp, overlapped -8dp under top bar)
        TelemetryViews.SigilDividerView sigilDiv = new TelemetryViews.SigilDividerView(this);
        LinearLayout.LayoutParams sdLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dpx(28));
        sdLp.topMargin = -dpx(8);
        root.addView(sigilDiv, sdLp);

        // Optional compact edge banner (mapping / download / low-RAM)
        mappingBanner = new LinearLayout(this);
        mappingBanner.setOrientation(LinearLayout.VERTICAL);
        mappingBanner.setPadding(dpx(20), dpx(2), dpx(20), dpx(6));
        mappingBanner.setVisibility(View.GONE);
        mappingBannerBar = new TelemetryViews.MeterBarView(this);
        mappingBanner.addView(mappingBannerBar, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dpx(2)));
        mappingBannerTv = new TextView(this);
        mappingBannerTv.setTextColor(TelemetryViews.INK2);
        mappingBannerTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        mappingBannerTv.setTypeface(HakoFonts.mono(this));
        LinearLayout.LayoutParams mtb = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        mtb.topMargin = dpx(5);
        mappingBanner.addView(mappingBannerTv, mtb);
        root.addView(mappingBanner);

        // --- Scrollable Feed + Jump-to-Latest button ---
        FrameLayout feedFrame = new FrameLayout(this);
        chatScroll = new ScrollView(this);
        chatScroll.setFillViewport(true);
        chatScroll.setVerticalScrollBarEnabled(false);

        chatContainer = new LinearLayout(this);
        chatContainer.setOrientation(LinearLayout.VERTICAL);
        chatScroll.addView(chatContainer, new FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER_HORIZONTAL));
        chatScroll.getViewTreeObserver().addOnScrollChangedListener(this::updateJumpButtonVisibility);
        feedFrame.addView(chatScroll, new FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        jumpLatestBtn = new TextView(this);
        jumpLatestBtn.setText("↓  Jump to latest");
        jumpLatestBtn.setTextColor(TelemetryViews.INK);
        jumpLatestBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        jumpLatestBtn.setTypeface(HakoFonts.sansMedium(this));
        jumpLatestBtn.setGravity(Gravity.CENTER);
        jumpLatestBtn.setMinHeight(dpx(40));
        jumpLatestBtn.setBackground(TelemetryViews.interactiveCut(
            this, TelemetryViews.CUT_BUTTON, TelemetryViews.SHEET, TelemetryViews.WELL, TelemetryViews.INK3, TelemetryViews.SHEET
        ));
        jumpLatestBtn.setPadding(dpx(16), dpx(8), dpx(16), dpx(8));
        jumpLatestBtn.setVisibility(View.GONE);
        jumpLatestBtn.setFocusable(true);
        jumpLatestBtn.setOnClickListener(v -> scrollToBottom());
        FrameLayout.LayoutParams jbLp = new FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL
        );
        jbLp.bottomMargin = dpx(10);
        feedFrame.addView(jumpLatestBtn, jbLp);

        root.addView(feedFrame, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // --- Bottom Composer (centered <= 720dp column matching Screen 01/06) ---
        LinearLayout composerHost = new LinearLayout(this);
        composerHost.setOrientation(LinearLayout.HORIZONTAL);
        composerHost.setGravity(Gravity.CENTER_HORIZONTAL);
        composerHost.setBackgroundColor(TelemetryViews.BG);

        composerCol = new LinearLayout(this);
        composerCol.setOrientation(LinearLayout.VERTICAL);
        composerCol.setLayoutParams(new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Context status strip above composer (`72x1dp` meter + `152 / 512 ctx` | `DSpark on · 5 threads`)
        LinearLayout ctxStrip = new LinearLayout(this);
        ctxStrip.setOrientation(LinearLayout.HORIZONTAL);
        ctxStrip.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams cslp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        cslp.bottomMargin = dpx(8);

        ctxMeter = new TelemetryViews.MeterBarView(this);
        LinearLayout.LayoutParams cmlp = new LinearLayout.LayoutParams(dpx(72), dpx(2));
        cmlp.rightMargin = dpx(10);
        ctxStrip.addView(ctxMeter, cmlp);

        ctxCountTv = new TextView(this);
        ctxCountTv.setText("0 / 512 ctx");
        ctxCountTv.setTextColor(TelemetryViews.INK3);
        ctxCountTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        ctxCountTv.setTypeface(HakoFonts.mono(this));
        ctxStrip.addView(ctxCountTv, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        composerRightTv = new TextView(this);
        composerRightTv.setText("no model");
        composerRightTv.setTextColor(TelemetryViews.INK3);
        composerRightTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        composerRightTv.setTypeface(HakoFonts.mono(this));
        ctxStrip.addView(composerRightTv);
        composerCol.addView(ctxStrip, cslp);

        // Input field (cut-10 well, 52dp min, grows to 5 lines) + 52x52 cut-10 Send/Stop button
        LinearLayout inputRow = new LinearLayout(this);
        inputRow.setOrientation(LinearLayout.HORIZONTAL);
        inputRow.setGravity(Gravity.BOTTOM);

        promptInput = new EditText(this);
        promptInput.setHint("Load a model to start");
        promptInput.setHintTextColor(TelemetryViews.INK3);
        promptInput.setTextColor(TelemetryViews.INK);
        promptInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        promptInput.setTypeface(HakoFonts.sans(this));
        promptInput.setBackground(TelemetryViews.interactiveCut(
            this, TelemetryViews.CUT_CARD, TelemetryViews.WELL, TelemetryViews.WELL, TelemetryViews.LINE, TelemetryViews.WELL
        ));
        promptInput.setMinHeight(dpx(52));
        promptInput.setPadding(dpx(18), dpx(13), dpx(18), dpx(13));
        promptInput.setMaxLines(5);
        promptInput.setVerticalScrollBarEnabled(true);
        promptInput.setImeOptions(EditorInfo.IME_ACTION_SEND);
        promptInput.setInputType(
            InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES | InputType.TYPE_TEXT_FLAG_MULTI_LINE
        );
        promptInput.setOnEditorActionListener((v, actionId, event) -> {
            if (actionId == EditorInfo.IME_ACTION_SEND) {
                onSendOrStop();
                return true;
            }
            return false;
        });
        promptInput.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int a, int b, int c) {}
            @Override public void onTextChanged(CharSequence s, int a, int b, int c) { syncSendButton(); }
            @Override public void afterTextChanged(Editable s) {}
        });
        LinearLayout.LayoutParams inLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        inLp.rightMargin = dpx(10);
        inputRow.addView(promptInput, inLp);

        sendBtn = new TextView(this);
        sendBtn.setText("↑");
        sendBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f);
        sendBtn.setTypeface(HakoFonts.sansSemiBold(this));
        sendBtn.setGravity(Gravity.CENTER);
        sendBtn.setFocusable(true);
        sendBtn.setOnClickListener(v -> onSendOrStop());
        inputRow.addView(sendBtn, new LinearLayout.LayoutParams(dpx(52), dpx(52)));

        composerCol.addView(inputRow);
        composerHost.addView(composerCol);

        View composerRule = new View(this);
        composerRule.setBackgroundColor(TelemetryViews.LINE);
        root.addView(composerRule, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, Math.max(1, dpx(1))));
        root.addView(composerHost);

        syncSendButton();
        setContentView(root);
    }

    private void syncSendButton() {
        if (sendBtn == null) return;
        if (generating.get()) {
            sendBtn.setEnabled(true);
            sendBtn.setText("■");
            sendBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
            sendBtn.setTextColor(TelemetryViews.INK);
            sendBtn.setBackground(TelemetryViews.interactiveCut(
                this, TelemetryViews.CUT_CARD, TelemetryViews.LINE, TelemetryViews.STOP_PRESSED, 0, TelemetryViews.LINE
            ));
            return;
        }
        boolean hasModel = (engineHandle != 0L);
        boolean hasText = promptInput != null && !promptInput.getText().toString().trim().isEmpty();
        boolean canSend = hasModel && hasText;
        sendBtn.setEnabled(canSend);
        sendBtn.setText("↑");
        sendBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f);
        sendBtn.setTextColor(canSend ? TelemetryViews.ON_SEAL : TelemetryViews.DISABLED);
        sendBtn.setBackground(canSend
            ? TelemetryViews.sealButton(this, TelemetryViews.CUT_CARD)
            : TelemetryViews.cut(this, TelemetryViews.CUT_CARD, TelemetryViews.WELL, TelemetryViews.LINE));
        if (promptInput != null) {
            promptInput.setHint(hasModel ? "Message Hako" : "Load a model to start");
        }
    }

    private void updateComposerStrip() {
        if (ctxCountTv == null) return;
        float frac = loadedMaxCtx > 0 ? (float) loadedKvUsed / (float) loadedMaxCtx : 0f;
        ctxMeter.setValue(frac, frac > 0.85f ? TelemetryViews.WARN : TelemetryViews.LIVE);
        ctxCountTv.setText(String.format(Locale.US, "%d / %d ctx", loadedKvUsed, loadedMaxCtx));
        if (engineHandle == 0L) {
            composerRightTv.setText("no model");
        } else {
            String spec = (attachedDrafterMode != null && specBlockSetting != 0)
                ? (attachedDrafterMode + " on · ") : "";
            composerRightTv.setText(String.format(Locale.US, "%s%d threads", spec, activeThreads));
        }
    }

    private void setTopStatus(String value, String unit, int color) {
        statusDiamond.setColor(color);
        statusValTv.setText(value);
        statusValTv.setTextColor(color);
        boolean largeFont = TelemetryViews.fontScale(this) >= 1.15f;
        statusUnitTv.setText(unit != null ? unit : "");
        statusUnitTv.setVisibility((!largeFont && unit != null && !unit.isEmpty()) ? View.VISIBLE : View.GONE);
    }

    private void detectHardware() {
        engineExec.execute(() -> {
            try {
                JSONObject o = new JSONObject(PocketNative.nativeDeviceInfo());
                deviceSimd = o.optString("simd_isa", "SIMD");
                deviceCores = o.optInt("logical_cores", o.optInt("physical_cores", 4));
                recommendedThreads = o.optInt("recommended_threads", Math.min(4, deviceCores));
                activeThreads = recommendedThreads;
                deviceTotalRamGiB = o.optLong("total_ram_bytes", 0L) / (1024.0 * 1024.0 * 1024.0);
                deviceAvailRamGiB = o.optLong("available_ram_bytes", 0L) / (1024.0 * 1024.0 * 1024.0);
                if (engineHandle == 0L && history.isEmpty()) {
                    ui.post(() -> renderEmptyState(false));
                }
            } catch (Throwable ignored) {}
        });
    }

    private void handleStartupIntent(Intent intent) {
        String pullUrl = intent != null ? intent.getStringExtra("pull_url") : null;
        String pullName = intent != null ? intent.getStringExtra("pull_name") : null;
        if (pullUrl != null && !pullUrl.isEmpty() && pullName != null && !pullName.isEmpty()) {
            startDownload(ModelSheetDialog.prettyModelName(pullName), "GGUF", pullName, pullUrl, 0L);
            return;
        }
        String explicitModel = intent != null ? intent.getStringExtra("model") : null;
        String autoPrompt = intent != null ? intent.getStringExtra("prompt") : null;
        int ctx = intent != null ? intent.getIntExtra("ctx", 1024) : 1024;
        int threads = intent != null ? intent.getIntExtra("threads", 0) : 0;
        int mTok = intent != null ? intent.getIntExtra("max_tokens", 256) : 256;
        float temp = intent != null ? intent.getFloatExtra("temp", 0.2f) : 0.2f;
        this.maxTokens = mTok;
        this.temperature = temp;

        if (explicitModel != null && !explicitModel.isEmpty()) {
            loadModel(explicitModel, ctx, threads, () -> {
                if (autoPrompt != null && !autoPrompt.isEmpty()) sendUserPrompt(autoPrompt, temp, mTok);
            });
            return;
        }

        List<File> found = discoverModels();
        if (!found.isEmpty()) {
            loadModel(found.get(0).getAbsolutePath(), ctx, threads, null);
        } else {
            renderEmptyState(false);
        }
    }

    private List<File> discoverModels() {
        List<File> result = new ArrayList<>();
        File[] dirs = new File[] {
            new File(getFilesDir(), "models"),
            getExternalFilesDir("models"),
            new File("/data/local/tmp")
        };
        for (File dir : dirs) {
            if (dir == null || !dir.exists() || !dir.isDirectory()) continue;
            File[] files = dir.listFiles();
            if (files == null) continue;
            for (File f : files) {
                String low = f.getName().toLowerCase(Locale.US);
                if (f.isFile() && f.canRead() && low.endsWith(".gguf")
                    && !low.startsWith("dflash") && !low.startsWith("dspark") && !low.startsWith("mmproj")
                    && f.length() > 1024 * 1024) {
                    result.add(f);
                }
            }
        }
        result.sort((a, b) -> {
            int pa = defaultModelPriority(a.getName());
            int pb = defaultModelPriority(b.getName());
            if (pa != pb) return Integer.compare(pa, pb);
            return a.getName().compareTo(b.getName());
        });
        return result;
    }

    private static int defaultModelPriority(String name) {
        String low = name.toLowerCase(Locale.US);
        if (low.contains("qwen3") && low.contains("2507")) return 0; // Universal Default
        if (low.contains("lfm3")) return 1;                          // Fast / Battery Default
        if (low.contains("minicpm5")) return 2;                      // Flagship 16GB+ Power-User
        return 10;
    }

    private File findCompanionDrafter(File modelFile) {
        File dir = modelFile.getParentFile();
        if (dir == null || !dir.isDirectory()) return null;
        String mlow = modelFile.getName().toLowerCase(Locale.US);
        String prefix = mlow.contains("inkling") ? "dspark" : (mlow.contains("muse") || mlow.contains("glimmer") ? "dflash" : null);
        if (prefix == null) return null;
        File[] files = dir.listFiles();
        if (files == null) return null;
        File best = null;
        for (File f : files) {
            String low = f.getName().toLowerCase(Locale.US);
            if (f.isFile() && low.startsWith(prefix) && low.endsWith(".gguf")) {
                if (best == null || low.contains("iq4") || low.contains("q4_")) best = f;
            }
        }
        return best;
    }

    private void loadModel(String path, int maxCtx, int threads, Runnable onLoaded) {
        if (generating.get()) {
            Toast.makeText(this, "Stop generation before switching models.", Toast.LENGTH_SHORT).show();
            return;
        }
        String pretty = ModelSheetDialog.prettyModelName(new File(path).getName());
        ui.post(() -> {
            modelNameTv.setText(pretty);
            setTopStatus("mapping", "", TelemetryViews.INK2);
            showMappingBanner("Mapping " + pretty + " · zero-copy mmap…", 0.45f, TelemetryViews.SEAL, null);
        });

        engineExec.execute(() -> {
            if (activeThread != null && !activeThread.turns.isEmpty()) chatStore.save(activeThread);
            if (engineHandle != 0L) {
                PocketNative.nativeFree(engineHandle);
                engineHandle = 0L;
            }
            long t0 = System.nanoTime();
            long h = PocketNative.nativeLoad(path, maxCtx, threads);
            double wallMs = (System.nanoTime() - t0) / 1_000_000.0;
            if (h == 0L) {
                String err = PocketNative.nativeLastError();
                ui.post(() -> {
                    modelNameTv.setText("No model");
                    setTopStatus("error", "", TelemetryViews.ERR);
                    showMappingBanner("Load failed · " + err, 1f, TelemetryViews.ERR, null);
                    syncSendButton();
                    updateComposerStrip();
                });
                return;
            }
            engineHandle = h;
            loadedModelPath = path;
            history.clear();
            tpsHistoryCount = 0;
            specBlockSetting = -1;
            File kvDir = new File(getFilesDir(), "kv_cache");
            if (!kvDir.exists()) kvDir.mkdirs();
            PocketNative.nativeSetKvCacheDir(h, kvDir.getAbsolutePath());
            refreshEngineInfoLocked(h, path, wallMs);
            activeThread = chatStore.createNew(loadedModelName);

            ui.post(() -> {
                modelNameTv.setText(ModelSheetDialog.prettyModelName(new File(path).getName()));
                setTopStatus("ready", "", TelemetryViews.LIVE);
                if ("Too Large".equalsIgnoreCase(loadedFitLabel)) {
                    showMappingBanner(
                        String.format(Locale.US, "Low RAM · %s exceeds %.2f GiB available",
                            TelemetryViews.formatSize(loadedSizeBytes), deviceAvailRamGiB),
                        1f, TelemetryViews.ERR, v -> openInspectorSheet()
                    );
                } else {
                    hideMappingBanner();
                }
                renderEmptyState(true);
                syncSendButton();
                updateComposerStrip();
                if (onLoaded != null) onLoaded.run();
            });
        });
    }

    private void refreshEngineInfoLocked(long h, String path, double fallbackMs) {
        try {
            JSONObject info = new JSONObject(PocketNative.nativeInfo(h));
            loadedModelName = info.optString("model_name", ModelSheetDialog.prettyModelName(new File(path).getName()));
            if (loadedModelName.isEmpty()) loadedModelName = ModelSheetDialog.prettyModelName(new File(path).getName());
            loadedArch = info.optString("architecture", "unknown");
            loadedQuant = info.optString("quantization", "GGUF");
            loadedSizeBytes = info.optLong("file_size_bytes", new File(path).length());
            loadedMmapMs = info.optDouble("load_time_ms", fallbackMs);
            loadedMaxCtx = info.optInt("max_ctx", loadedMaxCtx);
            loadedKvUsed = info.optInt("kv_used", 0);
            loadedKvMb = info.optDouble("kv_cache_bytes", 0.0) / (1024.0 * 1024.0);
            loadedKvQuant = info.optString("kv_quant", "Q8_0");
            activeThreads = info.optInt("threads", activeThreads);
            attachedDrafterMode = info.isNull("attached_drafter_mode") ? null : info.optString("attached_drafter_mode", null);
            attachedDrafterName = info.isNull("drafter_name") ? null : info.optString("drafter_name", null);
            vulkanActive = info.optBoolean("vulkan_active", false);
            loadedFitLabel = info.optString("fit_label", "Good Fit");
            long avail = info.optLong("available_ram_bytes", 0L);
            if (avail > 0) deviceAvailRamGiB = avail / (1024.0 * 1024.0 * 1024.0);
            long tot = info.optLong("total_ram_bytes", 0L);
            if (tot > 0) deviceTotalRamGiB = tot / (1024.0 * 1024.0 * 1024.0);
        } catch (Throwable ignored) {
            loadedModelName = ModelSheetDialog.prettyModelName(new File(path).getName());
            loadedSizeBytes = new File(path).length();
            loadedMmapMs = fallbackMs;
        }
    }

    /** Renders Screen 02 (Model Loaded) or Screen 03 (First Launch — No Model) matching PNG mocks. */
    private void renderEmptyState(boolean modelLoaded) {
        chatContainer.removeAllViews();

        // Centered Cybersigil spine watermark
        TelemetryViews.SigilSpineView spine = new TelemetryViews.SigilSpineView(this);
        LinearLayout.LayoutParams spLp = new LinearLayout.LayoutParams(dpx(176), dpx(196));
        spLp.gravity = Gravity.CENTER_HORIZONTAL;
        spLp.topMargin = dpx(4);
        spLp.bottomMargin = dpx(16);
        chatContainer.addView(spine, spLp);

        if (modelLoaded) {
            String pretty = loadedModelPath != null
                ? ModelSheetDialog.prettyModelName(new File(loadedModelPath).getName()) : loadedModelName;

            TextView headline = new TextView(this);
            headline.setText(pretty + " is loaded.");
            headline.setTextColor(TelemetryViews.INK);
            headline.setTextSize(TypedValue.COMPLEX_UNIT_SP, 28f);
            headline.setTypeface(HakoFonts.sansSemiBold(this));
            chatContainer.addView(headline);

            TextView sub = new TextView(this);
            sub.setText("Running entirely on this phone. Nothing you type leaves it.");
            sub.setTextColor(TelemetryViews.INK2);
            sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
            sub.setTypeface(HakoFonts.sans(this));
            sub.setLineSpacing(TelemetryViews.dp(this, 4f), 1.0f);
            LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            slp.topMargin = dpx(8);
            slp.bottomMargin = dpx(18);
            chatContainer.addView(sub, slp);

            // 3-fact cut-10 well card (taps open Engine Inspector!)
            LinearLayout facts = new LinearLayout(this);
            facts.setOrientation(LinearLayout.HORIZONTAL);
            facts.setBaselineAligned(false);
            facts.setBackground(TelemetryViews.interactiveCut(
                this, TelemetryViews.CUT_CARD, TelemetryViews.WELL, TelemetryViews.LINE, 0, TelemetryViews.WELL
            ));
            facts.setFocusable(true);
            facts.setOnClickListener(v -> openInspectorSheet());
            LinearLayout.LayoutParams flp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            flp.bottomMargin = dpx(20);

            facts.addView(makeFactCell(
                String.format(Locale.US, "%.1f ms", loadedMmapMs),
                "to map " + TelemetryViews.formatSize(loadedSizeBytes)
            ), new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            facts.addView(makeFactDivider());
            facts.addView(makeFactCell(
                attachedDrafterMode != null ? attachedDrafterMode : loadedKvQuant,
                attachedDrafterMode != null ? "drafter paired" : String.format(Locale.US, "%.0f MB KV", loadedKvMb)
            ), new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            facts.addView(makeFactDivider());
            facts.addView(makeFactCell(
                String.format(Locale.US, "%.2f GiB", deviceAvailRamGiB),
                "RAM free"
            ), new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            chatContainer.addView(facts, flp);

            // Hairline-separated starter prompt rows matching Screen 02
            chatContainer.addView(makeHairline());
            chatContainer.addView(makeStarterRow(
                "Python quicksort, typed and in place",
                "",
                "Write a clean, well-typed Python implementation of quicksort with in-place partitioning and brief comments.",
                0.0f, 160
            ));
            chatContainer.addView(makeHairline());
            chatContainer.addView(makeStarterRow(
                "Why memory bandwidth limits mobile decoding",
                "",
                "In a short markdown table and 3 bullets, explain why memory bandwidth dominates mobile LLM decoding.",
                0.2f, 180
            ));
            chatContainer.addView(makeHairline());
            chatContainer.addView(makeStarterRow(
                "Quick bench",
                "64 tok",
                "In two short sentences, explain why zero-copy memory mapping makes on-device LLMs boot instantly.",
                0.0f, 64
            ));
            chatContainer.addView(makeHairline());
        } else {
            // Screen 03: First Launch — No Model Installed
            TextView headline = new TextView(this);
            headline.setText("No model on this phone yet.");
            headline.setTextColor(TelemetryViews.INK);
            headline.setTextSize(TypedValue.COMPLEX_UNIT_SP, 28f);
            headline.setTypeface(HakoFonts.sansSemiBold(this));
            chatContainer.addView(headline);

            TextView sub = new TextView(this);
            sub.setText("Hako runs models entirely on this device. Pull one to start.");
            sub.setTextColor(TelemetryViews.INK2);
            sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
            sub.setTypeface(HakoFonts.sans(this));
            sub.setLineSpacing(TelemetryViews.dp(this, 4f), 1.0f);
            LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            slp.topMargin = dpx(8);
            slp.bottomMargin = dpx(18);
            chatContainer.addView(sub, slp);

            // Device spec table in cut-10 well matching Screen 03
            long freeDisk = 0L;
            try { freeDisk = new StatFs(getFilesDir().getAbsolutePath()).getAvailableBytes(); } catch (Throwable ignored) {}
            double goodCeil = Math.max(deviceAvailRamGiB * 0.98, deviceTotalRamGiB * 0.58) / 0.90;
            double loadCeil = (deviceTotalRamGiB * 0.72) / 0.90;

            LinearLayout devCard = new LinearLayout(this);
            devCard.setOrientation(LinearLayout.VERTICAL);
            devCard.setBackground(TelemetryViews.cut(this, TelemetryViews.CUT_CARD, TelemetryViews.WELL, 0));
            devCard.setPadding(dpx(16), dpx(12), dpx(16), dpx(12));

            devCard.addView(makeSpecRow(
                Build.MODEL != null && !Build.MODEL.isEmpty() ? Build.MODEL : "Android Device",
                String.format(Locale.US, "%s · %d cores", deviceSimd, deviceCores),
                true
            ));
            devCard.addView(makeHairline());
            devCard.addView(makeSpecRow("RAM", String.format(Locale.US, "%.2f GiB free of %.2f GiB", deviceAvailRamGiB, deviceTotalRamGiB), false));
            devCard.addView(makeHairline());
            devCard.addView(makeSpecRow("Storage", TelemetryViews.formatSize(freeDisk) + " free", false));
            devCard.addView(makeHairline());
            devCard.addView(makeSpecRow("Good fit up to", String.format(Locale.US, "%.1f GiB", goodCeil), false));
            devCard.addView(makeHairline());
            devCard.addView(makeSpecRow("Loads up to", String.format(Locale.US, "%.1f GiB", loadCeil), false));

            LinearLayout.LayoutParams dclp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            dclp.bottomMargin = dpx(16);
            chatContainer.addView(devCard, dclp);

            // Full-width vermilion cut-8 `↓ Pull from Hugging Face` CTA
            TextView pullCta = new TextView(this);
            pullCta.setText("↓  Pull from Hugging Face");
            pullCta.setTextColor(TelemetryViews.ON_SEAL);
            pullCta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
            pullCta.setTypeface(HakoFonts.sansSemiBold(this));
            pullCta.setGravity(Gravity.CENTER);
            pullCta.setMinHeight(dpx(50));
            pullCta.setBackground(TelemetryViews.sealButton(this, TelemetryViews.CUT_BUTTON));
            pullCta.setFocusable(true);
            pullCta.setOnClickListener(v -> openModelSheet(true));
            LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            plp.bottomMargin = dpx(20);
            chatContainer.addView(pullCta, plp);

            // Recommended Default quick-start card (RAM-tier aware)
            String[] rec = ModelSheetDialog.recommendedCatalogEntry(deviceTotalRamGiB);
            long recBytes = 2497281120L;
            try { recBytes = Long.parseLong(rec[4]); } catch (Throwable ignored) {}
            final String[] quickRec = rec;
            final long quickBytes = recBytes;

            TextView qsLbl = new TextView(this);
            qsLbl.setText(deviceTotalRamGiB > 0.0 && deviceTotalRamGiB < 6.5
                ? "Recommended for this phone (Fast / Low-RAM)"
                : "Recommended default");
            qsLbl.setTextColor(TelemetryViews.INK2);
            qsLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            qsLbl.setTypeface(HakoFonts.sansMedium(this));
            LinearLayout.LayoutParams qslp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            qslp.bottomMargin = dpx(10);
            chatContainer.addView(qsLbl, qslp);

            LinearLayout smolCard = new LinearLayout(this);
            smolCard.setOrientation(LinearLayout.HORIZONTAL);
            smolCard.setGravity(Gravity.CENTER_VERTICAL);
            smolCard.setBackground(TelemetryViews.interactiveCut(
                this, TelemetryViews.CUT_CARD, TelemetryViews.WELL, TelemetryViews.LINE, 0, TelemetryViews.WELL
            ));
            smolCard.setPadding(dpx(16), dpx(14), dpx(14), dpx(14));
            smolCard.setFocusable(true);
            smolCard.setOnClickListener(v -> {
                startDownload(quickRec[0], quickRec[1], quickRec[2], quickRec[3], quickBytes);
                openModelSheet(true);
            });

            LinearLayout scol = new LinearLayout(this);
            scol.setOrientation(LinearLayout.VERTICAL);
            TextView sn = new TextView(this);
            sn.setText(quickRec[0]);
            sn.setTextColor(TelemetryViews.INK);
            sn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
            sn.setTypeface(HakoFonts.sansSemiBold(this));
            scol.addView(sn);

            TextView sm = new TextView(this);
            sm.setText(quickRec[1] + " · " + TelemetryViews.formatSize(quickBytes));
            sm.setTextColor(TelemetryViews.INK3);
            sm.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            sm.setTypeface(HakoFonts.mono(this));
            scol.addView(sm);
            smolCard.addView(scol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            TextView getTv = new TextView(this);
            getTv.setText("↓  Get");
            getTv.setTextColor(TelemetryViews.INK);
            getTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            getTv.setTypeface(HakoFonts.sansSemiBold(this));
            smolCard.addView(getTv);
            chatContainer.addView(smolCard);
        }
    }

    private View makeFactCell(String value, String label) {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dpx(12), dpx(12), dpx(10), dpx(12));

        TextView v = new TextView(this);
        v.setText(value);
        v.setTextColor(TelemetryViews.INK);
        v.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        v.setTypeface(HakoFonts.monoMedium(this));
        v.setSingleLine(true);
        col.addView(v);

        TextView l = new TextView(this);
        l.setText(label);
        l.setTextColor(TelemetryViews.INK3);
        l.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        l.setTypeface(HakoFonts.sans(this));
        LinearLayout.LayoutParams llp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        llp.topMargin = dpx(3);
        col.addView(l, llp);
        return col;
    }

    private View makeFactDivider() {
        View v = new View(this);
        v.setBackgroundColor(TelemetryViews.LINE);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            Math.max(1, dpx(1)), ViewGroup.LayoutParams.MATCH_PARENT);
        lp.topMargin = dpx(10);
        lp.bottomMargin = dpx(10);
        v.setLayoutParams(lp);
        return v;
    }

    private View makeSpecRow(String left, String right, boolean header) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, dpx(10), 0, dpx(10));

        TextView l = new TextView(this);
        l.setText(left);
        l.setTextColor(header ? TelemetryViews.INK : TelemetryViews.INK2);
        l.setTextSize(TypedValue.COMPLEX_UNIT_SP, header ? 15f : 13.5f);
        l.setTypeface(header ? HakoFonts.sansSemiBold(this) : HakoFonts.sans(this));
        row.addView(l, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView r = new TextView(this);
        r.setText(right);
        r.setTextColor(header ? TelemetryViews.INK3 : TelemetryViews.INK);
        r.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        r.setTypeface(HakoFonts.mono(this));
        row.addView(r);
        return row;
    }

    private View makeStarterRow(String label, String hintRight, String prompt, float temp, int maxTok) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setMinimumHeight(dpx(50));
        row.setBackground(TelemetryViews.interactiveCut(this, 0f, 0, TelemetryViews.WELL, 0, 0));
        row.setPadding(dpx(2), dpx(12), dpx(2), dpx(12));
        row.setFocusable(true);
        row.setOnClickListener(v -> sendUserPrompt(prompt, temp, maxTok));

        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(TelemetryViews.INK);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        tv.setTypeface(HakoFonts.sans(this));
        row.addView(tv, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        if (hintRight != null && !hintRight.isEmpty()) {
            TextView hr = new TextView(this);
            hr.setText(hintRight + "  ");
            hr.setTextColor(TelemetryViews.INK3);
            hr.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
            hr.setTypeface(HakoFonts.mono(this));
            row.addView(hr);
        }

        TextView arrow = new TextView(this);
        arrow.setText("→");
        arrow.setTextColor(TelemetryViews.INK2);
        arrow.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f);
        row.addView(arrow);
        return row;
    }

    private View makeHairline() {
        View v = new View(this);
        v.setBackgroundColor(TelemetryViews.LINE);
        v.setLayoutParams(new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, Math.max(1, dpx(1))));
        return v;
    }

    private void onSendOrStop() {
        if (generating.get()) {
            if (engineHandle != 0L) PocketNative.nativeCancel(engineHandle);
            return;
        }
        String text = promptInput.getText().toString().trim();
        if (text.isEmpty() || engineHandle == 0L) return;
        promptInput.setText("");
        sendUserPrompt(text, temperature, maxTokens);
    }

    private void sendUserPrompt(String userText, float temp, int maxTok) {
        if (engineHandle == 0L) {
            openModelSheet(true);
            return;
        }
        if (!generating.compareAndSet(false, true)) return;

        if (history.isEmpty()) chatContainer.removeAllViews();
        if (activeThread == null) activeThread = chatStore.createNew(loadedModelName);
        activeThread.modelName = loadedModelName;

        addUserBubble(userText);
        final TurnViews tv = addAssistantTurn(userText);
        final boolean[] thinkExpanded = new boolean[] { false };
        final long genStartMs = System.currentTimeMillis();
        final long[] thinkEndMs = new long[] { 0L };

        syncSendButton();
        setTopStatus("prefill", "", TelemetryViews.INK2);
        beginForegroundWork("Hako · " + loadedModelName, "Reading your prompt…");

        history.add(new String[] { "user", userText });
        activeThread.turns.add(new ChatStore.Turn("user", userText, null, 0.0));
        chatStore.save(activeThread);

        final JSONArray msgs = new JSONArray();
        try {
            if (systemPrompt != null && !systemPrompt.isEmpty()) {
                JSONObject sys = new JSONObject();
                sys.put("role", "system");
                sys.put("content", systemPrompt);
                msgs.put(sys);
            }
            for (String[] pair : history) {
                JSONObject m = new JSONObject();
                m.put("role", pair[0]);
                m.put("content", pair[1]);
                msgs.put(m);
            }
        } catch (Throwable ignored) {}

        final StringBuilder fullReply = new StringBuilder();
        final long[] lastUiMs = new long[] { 0L };
        final long[] lastNotifMs = new long[] { 0L };
        final long[] decodeStartMs = new long[] { 0L };
        final long[] lastSparkSampleMs = new long[] { 0L };
        final int[] tokCount = new int[] { 0 };
        final long prefillStartMs = System.currentTimeMillis();

        engineExec.execute(() -> {
            String statsJson = "{\"error\":\"generation aborted\"}";
            try {
                statsJson = PocketNative.nativeGenerateChat(
                    engineHandle,
                    msgs.toString(),
                    temp,
                    0.9f,
                    40,
                    maxTok,
                    new PocketNative.TokenListener() {
                        @Override
                        public void onPrefill(int processed, int total) {
                            if (total <= 0) return;
                            float frac = Math.max(0f, Math.min(1f, (float) processed / (float) total));
                            int pct = Math.round(frac * 100f);
                            double elapsedS = Math.max(0.05, (System.currentTimeMillis() - prefillStartMs) / 1000.0);
                            double pfTps = processed > 0 ? processed / elapsedS : 0.0;
                            String subMeta = (pfTps > 0.2 && processed < total)
                                ? String.format(Locale.US, "%d%% · %.1f tok/s · about %.0f s left",
                                    pct, pfTps, Math.max(1.0, (total - processed) / pfTps))
                                : String.format(Locale.US, "%d%%", pct);

                            long now = System.currentTimeMillis();
                            if (now - lastNotifMs[0] >= 750 || processed == total) {
                                lastNotifMs[0] = now;
                                updateForegroundProgress(
                                    "Hako · " + loadedModelName,
                                    String.format(Locale.US, "Reading prompt · %d / %d tok (%d%%)", processed, total, pct),
                                    Math.round(frac * 1000f)
                                );
                            }
                            ui.post(() -> {
                                setTopStatus("prefill", pct + "%", TelemetryViews.INK2);
                                tv.prefillCountTv.setText(String.format(Locale.US, "%d / %d tok", processed, total));
                                tv.prefillBar.setValue(frac, TelemetryViews.INK);
                                tv.prefillSubTv.setText(subMeta);
                            });
                        }

                        @Override
                        public void onToken(String piece, double decodeTps, int kvUsed, int kvMax) {
                            long now = System.currentTimeMillis();
                            boolean firstTok = (tokCount[0] == 0);
                            tokCount[0]++;
                            if (firstTok) {
                                decodeStartMs[0] = now;
                                lastTtftSec = Math.max(0.05, (now - prefillStartMs) / 1000.0);
                            }
                            fullReply.append(piece);
                            loadedKvUsed = kvUsed;
                            loadedMaxCtx = kvMax;
                            boolean validRate = (tokCount[0] >= 2 && (now - decodeStartMs[0]) >= 200
                                && decodeTps > 0.05 && decodeTps < 200.0);
                            if (validRate) {
                                lastDecodeTps = decodeTps;
                                if (now - lastSparkSampleMs[0] >= 180) {
                                    lastSparkSampleMs[0] = now;
                                    recordTpsSample((float) decodeTps);
                                }
                            }
                            final double shownTps = validRate ? decodeTps : lastDecodeTps;
                            if (thinkEndMs[0] == 0L && fullReply.indexOf("</think>") >= 0) {
                                thinkEndMs[0] = now;
                            }
                            if (now - lastNotifMs[0] >= 1200) {
                                lastNotifMs[0] = now;
                                updateForegroundProgress(
                                    "Hako · " + loadedModelName,
                                    shownTps > 0.05
                                        ? String.format(Locale.US, "%.1f tok/s · %d / %d ctx", shownTps, kvUsed, kvMax)
                                        : String.format(Locale.US, "Generating · %d / %d ctx", kvUsed, kvMax),
                                    -1
                                );
                            }
                            if (firstTok || now - lastUiMs[0] >= 55) {
                                lastUiMs[0] = now;
                                final String snap = fullReply.toString();
                                final double thinkSec = thinkEndMs[0] > 0
                                    ? (thinkEndMs[0] - (decodeStartMs[0] > 0 ? decodeStartMs[0] : genStartMs)) / 1000.0
                                    : (now - (decodeStartMs[0] > 0 ? decodeStartMs[0] : genStartMs)) / 1000.0;
                                ui.post(() -> {
                                    if (firstTok) {
                                        tv.prefillBox.setVisibility(View.GONE);
                                        tv.bodyContainer.setVisibility(View.VISIBLE);
                                        tv.footerRow.setVisibility(View.VISIBLE);
                                    }
                                    boolean stick = isNearBottom();
                                    MarkdownFormatter.renderInto(
                                        MainActivity.this, tv.bodyContainer, snap, thinkSec, true, thinkExpanded
                                    );
                                    if (shownTps > 0.05) {
                                        setTopStatus(String.format(Locale.US, "%.1f", shownTps), "tok/s", TelemetryViews.LIVE);
                                        setFooterText(tv.footerStatsTv, shownTps, null, -1, 0, true);
                                    } else {
                                        setTopStatus("decode", "", TelemetryViews.LIVE);
                                        tv.footerStatsTv.setText("streaming");
                                    }
                                    updateComposerStrip();
                                    if (stick) scrollToBottom();
                                    else updateJumpButtonVisibility();
                                });
                            }
                        }
                    }
                );
            } catch (Throwable t) {
                statsJson = "{\"error\":\"" + String.valueOf(t.getMessage()).replace("\"", "'") + "\"}";
            } finally {
                endForegroundWork();
                generating.set(false);
            }

            final String finalText = fullReply.toString();
            double finalDecodeTps = 0.0;
            String specMode = null;
            double accPct = -1.0;
            int genTok = 0;
            String plainStats = "";
            try {
                JSONObject st = new JSONObject(statsJson);
                if (st.has("error")) {
                    plainStats = "Error · " + st.getString("error");
                } else {
                    finalDecodeTps = st.optDouble("decode_tps", 0.0);
                    lastTtftSec = st.optDouble("ttft_ms", 0.0) / 1000.0;
                    genTok = st.optInt("generated_tokens", 0);
                    specMode = st.isNull("speculative_mode") ? null : st.optString("speculative_mode", null);
                    accPct = st.optDouble("speculative_acceptance_pct", -1.0);
                    double avgStep = st.optDouble("avg_tok_per_step", 1.0);
                    if (avgStep > 0) lastAvgStep = avgStep;
                    long kvBytes = st.optLong("kv_cache_bytes", 0L);
                    if (kvBytes > 0) loadedKvMb = kvBytes / (1024.0 * 1024.0);
                    plainStats = formatPlainFooter(finalDecodeTps, specMode, accPct, genTok);
                }
            } catch (Throwable ignored) {}

            final double fTps = finalDecodeTps;
            final String fSpec = specMode;
            final double fAcc = accPct;
            final int fGen = genTok;
            final String fPlain = plainStats;
            final double thinkSec = thinkEndMs[0] > 0
                ? (thinkEndMs[0] - (decodeStartMs[0] > 0 ? decodeStartMs[0] : genStartMs)) / 1000.0
                : 0.0;
            final String cleanReply = stripThinkBlock(finalText);

            if (!finalText.isEmpty()) {
                history.add(new String[] { "assistant", cleanReply.isEmpty() ? finalText : cleanReply });
                activeThread.turns.add(new ChatStore.Turn("assistant", finalText, fPlain, thinkSec));
                chatStore.save(activeThread);
            }

            ui.post(() -> {
                tv.prefillBox.setVisibility(View.GONE);
                tv.bodyContainer.setVisibility(View.VISIBLE);
                tv.footerRow.setVisibility(View.VISIBLE);
                MarkdownFormatter.renderInto(
                    MainActivity.this, tv.bodyContainer, finalText, thinkSec, false, thinkExpanded
                );
                if (fTps > 0) {
                    setFooterText(tv.footerStatsTv, fTps, fSpec, fAcc, fGen, false);
                    setTopStatus(String.format(Locale.US, "%.1f", fTps), "tok/s", TelemetryViews.LIVE);
                } else {
                    tv.footerStatsTv.setText(fPlain.isEmpty() ? "stopped" : fPlain);
                    setTopStatus("ready", "", TelemetryViews.LIVE);
                }
                tv.copyReplyBtn.setVisibility(View.VISIBLE);
                tv.copyReplyBtn.setOnClickListener(v -> {
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) {
                        String copyTxt = cleanReply.isEmpty() ? finalText : cleanReply;
                        cm.setPrimaryClip(ClipData.newPlainText("hako_reply", copyTxt));
                        Toast.makeText(MainActivity.this, "Reply copied", Toast.LENGTH_SHORT).show();
                    }
                });
                tv.retryReplyBtn.setVisibility(View.VISIBLE);
                tv.retryReplyBtn.setOnClickListener(v -> {
                    if (!generating.get()) sendUserPrompt(userText, temp, maxTok);
                });
                tv.flagReplyBtn.setVisibility(View.VISIBLE);
                tv.flagReplyBtn.setOnClickListener(v -> showFlagOutputDialog(tv, cleanReply.isEmpty() ? finalText : cleanReply));
                syncSendButton();
                updateComposerStrip();
                if (isNearBottom()) scrollToBottom();
            });
        });
    }

    private String formatPlainFooter(double tps, String specMode, double accPct, int genTok) {
        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "%.1f tok/s", tps));
        if (specMode != null && accPct >= 0.0) {
            sb.append(String.format(Locale.US, " · %s %.0f%%", specMode, accPct));
        }
        if (genTok > 0) sb.append(String.format(Locale.US, " · %d tok", genTok));
        return sb.toString();
    }

    private void setFooterText(TextView tv, double tps, String specMode, double accPct, int genTok, boolean streaming) {
        SpannableStringBuilder sb = new SpannableStringBuilder();
        String rate = String.format(Locale.US, "%.1f tok/s", tps);
        sb.append(rate);
        sb.setSpan(new ForegroundColorSpan(TelemetryViews.LIVE), 0, rate.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        if (streaming) {
            sb.append(" · streaming");
        } else {
            if (specMode != null && accPct >= 0.0) {
                sb.append(String.format(Locale.US, " · %s %.0f%%", specMode, accPct));
            }
            if (genTok > 0) sb.append(String.format(Locale.US, " · %d tok", genTok));
        }
        tv.setText(sb);
    }

    private void recordTpsSample(float tps) {
        if (tps <= 0f || Float.isNaN(tps) || Float.isInfinite(tps)) return;
        synchronized (tpsHistory) {
            if (tpsHistoryCount < tpsHistory.length) tpsHistory[tpsHistoryCount++] = tps;
            else {
                System.arraycopy(tpsHistory, 1, tpsHistory, 0, tpsHistory.length - 1);
                tpsHistory[tpsHistory.length - 1] = tps;
            }
        }
    }

    /** User message: cut-10 well, right-aligned, maxWidth 304dp, Instrument Sans 15/22. */
    private void addUserBubble(String text) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setGravity(Gravity.END);
        LinearLayout.LayoutParams wlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        wlp.bottomMargin = dpx(18);

        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(TelemetryViews.INK);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        tv.setTypeface(HakoFonts.sans(this));
        tv.setLineSpacing(TelemetryViews.dp(this, 4f), 1.0f);
        tv.setBackground(TelemetryViews.cut(this, TelemetryViews.CUT_CARD, TelemetryViews.WELL, 0));
        tv.setPadding(dpx(16), dpx(11), dpx(16), dpx(11));
        tv.setMaxWidth(dpx(304));
        wrap.addView(tv);

        chatContainer.addView(wrap, wlp);
        scrollToBottom();
    }

    private static final class TurnViews {
        LinearLayout prefillBox;
        TextView prefillCountTv;
        TelemetryViews.MeterBarView prefillBar;
        TextView prefillSubTv;
        LinearLayout bodyContainer;
        LinearLayout footerRow;
        TextView footerStatsTv;
        TextView copyReplyBtn;
        TextView retryReplyBtn;
        TextView flagReplyBtn;
    }

    /** Borderless assistant turn + real chunk-step Prefill row (Screen 13) + Copy/Retry footer (Screen 01). */
    private TurnViews addAssistantTurn(String promptForRetry) {
        TurnViews tv = new TurnViews();
        LinearLayout turn = new LinearLayout(this);
        turn.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dpx(22);

        // Real inline Prefill row (ANATOMY.md / Screen 13)
        tv.prefillBox = new LinearLayout(this);
        tv.prefillBox.setOrientation(LinearLayout.VERTICAL);
        LinearLayout pfTop = new LinearLayout(this);
        pfTop.setOrientation(LinearLayout.HORIZONTAL);
        TextView pfLbl = new TextView(this);
        pfLbl.setText("Reading your prompt");
        pfLbl.setTextColor(TelemetryViews.INK2);
        pfLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        pfLbl.setTypeface(HakoFonts.sans(this));
        pfTop.addView(pfLbl, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        tv.prefillCountTv = new TextView(this);
        tv.prefillCountTv.setText("0 tok");
        tv.prefillCountTv.setTextColor(TelemetryViews.INK2);
        tv.prefillCountTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        tv.prefillCountTv.setTypeface(HakoFonts.mono(this));
        pfTop.addView(tv.prefillCountTv);
        tv.prefillBox.addView(pfTop);

        tv.prefillBar = new TelemetryViews.MeterBarView(this);
        tv.prefillBar.setValue(0.02f, TelemetryViews.INK);
        LinearLayout.LayoutParams pblp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dpx(2));
        pblp.topMargin = dpx(10);
        pblp.bottomMargin = dpx(8);
        tv.prefillBox.addView(tv.prefillBar, pblp);

        LinearLayout pfBot = new LinearLayout(this);
        pfBot.setOrientation(LinearLayout.HORIZONTAL);
        pfBot.setGravity(Gravity.CENTER_VERTICAL);
        tv.prefillSubTv = new TextView(this);
        tv.prefillSubTv.setText("starting…");
        tv.prefillSubTv.setTextColor(TelemetryViews.INK3);
        tv.prefillSubTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        tv.prefillSubTv.setTypeface(HakoFonts.mono(this));
        pfBot.addView(tv.prefillSubTv, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView pfCancel = new TextView(this);
        pfCancel.setText("Cancel");
        pfCancel.setTextColor(TelemetryViews.INK);
        pfCancel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        pfCancel.setTypeface(HakoFonts.sansMedium(this));
        pfCancel.setPadding(dpx(10), dpx(6), dpx(2), dpx(6));
        pfCancel.setOnClickListener(v -> {
            if (engineHandle != 0L) PocketNative.nativeCancel(engineHandle);
        });
        pfBot.addView(pfCancel);
        tv.prefillBox.addView(pfBot);
        turn.addView(tv.prefillBox);

        // Borderless Markdown body container
        tv.bodyContainer = new LinearLayout(this);
        tv.bodyContainer.setOrientation(LinearLayout.VERTICAL);
        tv.bodyContainer.setVisibility(View.GONE);
        turn.addView(tv.bodyContainer);

        // Turn footer: mono stats left, Copy + Retry 44dp targets right
        tv.footerRow = new LinearLayout(this);
        tv.footerRow.setOrientation(LinearLayout.HORIZONTAL);
        tv.footerRow.setGravity(Gravity.CENTER_VERTICAL);
        tv.footerRow.setVisibility(View.GONE);
        LinearLayout.LayoutParams flp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        flp.topMargin = dpx(6);

        tv.footerStatsTv = new TextView(this);
        tv.footerStatsTv.setTextColor(TelemetryViews.INK3);
        tv.footerStatsTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        tv.footerStatsTv.setTypeface(HakoFonts.mono(this));
        tv.footerRow.addView(tv.footerStatsTv, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        tv.copyReplyBtn = new TextView(this);
        tv.copyReplyBtn.setText("❐");
        tv.copyReplyBtn.setTextColor(TelemetryViews.INK2);
        tv.copyReplyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f);
        tv.copyReplyBtn.setGravity(Gravity.CENTER);
        tv.copyReplyBtn.setMinWidth(dpx(40));
        tv.copyReplyBtn.setMinHeight(dpx(40));
        tv.copyReplyBtn.setBackground(TelemetryViews.interactiveCut(this, TelemetryViews.CUT_CHIP, 0, TelemetryViews.WELL, 0, 0));
        tv.copyReplyBtn.setVisibility(View.GONE);
        tv.footerRow.addView(tv.copyReplyBtn);

        tv.retryReplyBtn = new TextView(this);
        tv.retryReplyBtn.setText("↺");
        tv.retryReplyBtn.setTextColor(TelemetryViews.INK2);
        tv.retryReplyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f);
        tv.retryReplyBtn.setGravity(Gravity.CENTER);
        tv.retryReplyBtn.setMinWidth(dpx(40));
        tv.retryReplyBtn.setMinHeight(dpx(40));
        tv.retryReplyBtn.setBackground(TelemetryViews.interactiveCut(this, TelemetryViews.CUT_CHIP, 0, TelemetryViews.WELL, 0, 0));
        tv.retryReplyBtn.setVisibility(View.GONE);
        tv.footerRow.addView(tv.retryReplyBtn);

        tv.flagReplyBtn = new TextView(this);
        tv.flagReplyBtn.setText("⚑");
        tv.flagReplyBtn.setContentDescription("Report AI output");
        tv.flagReplyBtn.setTextColor(TelemetryViews.INK3);
        tv.flagReplyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        tv.flagReplyBtn.setGravity(Gravity.CENTER);
        tv.flagReplyBtn.setMinWidth(dpx(40));
        tv.flagReplyBtn.setMinHeight(dpx(40));
        tv.flagReplyBtn.setBackground(TelemetryViews.interactiveCut(this, TelemetryViews.CUT_CHIP, 0, TelemetryViews.WELL, 0, 0));
        tv.flagReplyBtn.setVisibility(View.GONE);
        tv.footerRow.addView(tv.flagReplyBtn);

        turn.addView(tv.footerRow, flp);
        chatContainer.addView(turn, lp);
        scrollToBottom();
        return tv;
    }

    private void openHistorySheet() {
        new HistorySheetDialog(this, new HistorySheetDialog.Callbacks() {
            @Override public List<ChatStore.ThreadSummary> listThreads() { return chatStore.listSummaries(); }
            @Override public String getActiveThreadId() { return activeThread != null ? activeThread.id : ""; }

            @Override
            public void onNewChat() {
                if (generating.get()) {
                    Toast.makeText(MainActivity.this, "Stop generation first.", Toast.LENGTH_SHORT).show();
                    return;
                }
                if (activeThread != null && !activeThread.turns.isEmpty()) chatStore.save(activeThread);
                activeThread = chatStore.createNew(loadedModelName);
                history.clear();
                loadedKvUsed = 0;
                if (engineHandle != 0L) engineExec.execute(() -> PocketNative.nativeReset(engineHandle));
                renderEmptyState(engineHandle != 0L);
                updateComposerStrip();
            }

            @Override
            public void onOpenThread(String id) {
                if (generating.get()) {
                    Toast.makeText(MainActivity.this, "Stop generation before switching chats.", Toast.LENGTH_SHORT).show();
                    return;
                }
                if (activeThread != null && !activeThread.turns.isEmpty()) chatStore.save(activeThread);
                ChatStore.Thread loaded = chatStore.load(id);
                if (loaded == null) return;
                activeThread = loaded;
                history.clear();
                loadedKvUsed = 0;
                if (engineHandle != 0L) engineExec.execute(() -> PocketNative.nativeReset(engineHandle));
                chatContainer.removeAllViews();
                for (ChatStore.Turn t : loaded.turns) {
                    history.add(new String[] { t.role, t.content });
                    if ("user".equals(t.role)) {
                        addUserBubble(t.content);
                    } else {
                        TurnViews tv = addAssistantTurn("");
                        tv.prefillBox.setVisibility(View.GONE);
                        tv.bodyContainer.setVisibility(View.VISIBLE);
                        tv.footerRow.setVisibility(View.VISIBLE);
                        MarkdownFormatter.renderInto(
                            MainActivity.this, tv.bodyContainer, t.content, t.thinkSec, false, new boolean[] { false }
                        );
                        tv.footerStatsTv.setText(t.statsLine != null ? t.statsLine : "saved turn");
                        tv.copyReplyBtn.setVisibility(View.VISIBLE);
                        final String savedTxt = t.content;
                        tv.copyReplyBtn.setOnClickListener(v -> {
                            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                            if (cm != null) {
                                cm.setPrimaryClip(ClipData.newPlainText("hako_reply", savedTxt));
                                Toast.makeText(MainActivity.this, "Reply copied", Toast.LENGTH_SHORT).show();
                            }
                        });
                    }
                }
                updateComposerStrip();
                scrollToBottom();
            }

            @Override
            public void onDeleteThread(String id) {
                chatStore.delete(id);
                if (activeThread != null && id.equals(activeThread.id)) {
                    activeThread = chatStore.createNew(loadedModelName);
                    history.clear();
                    if (engineHandle != 0L) engineExec.execute(() -> PocketNative.nativeReset(engineHandle));
                    renderEmptyState(engineHandle != 0L);
                    updateComposerStrip();
                }
            }
        }).show();
    }

    private void openModelSheet(boolean scrollToPull) {
        activeModelSheet = new ModelSheetDialog(this, new ModelSheetDialog.Callbacks() {
            @Override public List<File> discoverModels() { return MainActivity.this.discoverModels(); }
            @Override public File findCompanionDrafter(File f) { return MainActivity.this.findCompanionDrafter(f); }
            @Override public String getLoadedModelPath() { return loadedModelPath; }
            @Override public void onSelectModel(File file) { loadModel(file.getAbsolutePath(), loadedMaxCtx, 0, null); }

            @Override
            public void onDeleteModel(File file, boolean alsoDeleteDrafter) {
                boolean wasLoaded = loadedModelPath != null && loadedModelPath.equals(file.getAbsolutePath());
                File drafter = alsoDeleteDrafter ? findCompanionDrafter(file) : null;
                if (wasLoaded && engineHandle != 0L) {
                    final long h = engineHandle;
                    engineHandle = 0L;
                    loadedModelPath = null;
                    loadedModelName = "No model";
                    engineExec.execute(() -> PocketNative.nativeFree(h));
                }
                boolean ok = file.delete();
                if (drafter != null) drafter.delete();
                // Clean up any persisted disk KV prefix cache for the deleted model
                File kvDir = new File(getFilesDir(), "kv_cache");
                File[] kvFiles = kvDir.listFiles();
                if (kvFiles != null) {
                    String prefix = file.getName();
                    for (File kf : kvFiles) {
                        if (kf.getName().startsWith(prefix + ".")) kf.delete();
                    }
                }
                if (ok) Toast.makeText(MainActivity.this, "Deleted " + file.getName(), Toast.LENGTH_SHORT).show();
                if (wasLoaded) {
                    modelNameTv.setText("No model");
                    setTopStatus("no model", "", TelemetryViews.INK3);
                    renderEmptyState(false);
                    syncSendButton();
                    updateComposerStrip();
                }
            }

            @Override public void onStartDownload(String displayName, String quantTag, String fileName, String url, long expectedBytes) {
                startDownload(displayName, quantTag, fileName, url, expectedBytes);
            }
            @Override public void onPauseDownload() { downloadManager.pause(); }
            @Override public void onResumeDownload() {
                dlUiState.state = ModelSheetDialog.DlVisualState.IN_PROGRESS;
                beginForegroundWork("Downloading " + dlUiState.displayName, "Resuming…");
                downloadManager.resume(makeDownloadListener());
                if (activeModelSheet != null) activeModelSheet.refreshDownloadCard();
            }
            @Override public void onCancelDownload() {
                downloadManager.cancel();
                dlUiState.state = ModelSheetDialog.DlVisualState.NONE;
                hideMappingBanner();
                if (activeModelSheet != null) activeModelSheet.refreshDownloadCard();
            }
            @Override public void onRetryDownload() {
                if (dlUiState.fileName != null && !dlUiState.fileName.isEmpty() && dlUiState.url != null) {
                    startDownload(dlUiState.displayName, dlUiState.quantTag, dlUiState.fileName, dlUiState.url, dlUiState.total);
                }
            }
            @Override public ModelSheetDialog.DownloadUiState getDownloadUiState() { return dlUiState; }
        }, scrollToPull);
        activeModelSheet.show();
    }

    private void openInspectorSheet() {
        int cpuHwMaxMhz = 0;
        int cpuCapMhz = 0;
        boolean cpuClamped = false;
        String cpuClockStatus = "";
        try {
            JSONObject dev = new JSONObject(PocketNative.nativeDeviceInfo());
            long avail = dev.optLong("available_ram_bytes", 0L);
            if (avail > 0) deviceAvailRamGiB = avail / (1024.0 * 1024.0 * 1024.0);
            long tot = dev.optLong("total_ram_bytes", 0L);
            if (tot > 0) deviceTotalRamGiB = tot / (1024.0 * 1024.0 * 1024.0);
            cpuHwMaxMhz = dev.optInt("cpu_hw_max_mhz", 0);
            cpuCapMhz = dev.optInt("cpu_cap_mhz", 0);
            cpuClamped = dev.optBoolean("cpu_clamped", false);
            cpuClockStatus = dev.optString("cpu_clock_status", "");
        } catch (Throwable ignored) {}

        InspectorSheetDialog.EngineSnapshot snap = new InspectorSheetDialog.EngineSnapshot();
        snap.deviceSimd = deviceSimd;
        snap.cpuHwMaxMhz = cpuHwMaxMhz;
        snap.cpuCapMhz = cpuCapMhz;
        snap.cpuClamped = cpuClamped;
        snap.cpuClockStatus = cpuClockStatus;
        snap.logicalCores = deviceCores;
        snap.recommendedThreads = recommendedThreads;
        snap.activeThreads = activeThreads;
        snap.availRamGb = deviceAvailRamGiB;
        snap.totalRamGb = deviceTotalRamGiB;
        snap.kvUsed = loadedKvUsed;
        snap.kvMax = loadedMaxCtx;
        snap.kvMb = loadedKvMb;
        snap.kvQuant = loadedKvQuant;
        snap.attachedDrafterMode = attachedDrafterMode;
        snap.drafterName = attachedDrafterName;
        snap.specBlockSetting = specBlockSetting;
        snap.temperature = temperature;
        snap.maxTokens = maxTokens;
        snap.systemPrompt = systemPrompt;
        snap.vulkanActive = vulkanActive;
        snap.isGenerating = generating.get();
        snap.lastTps = lastDecodeTps;
        snap.lastTtftSec = lastTtftSec;
        snap.lastAvgStep = lastAvgStep;
        synchronized (tpsHistory) {
            snap.tpsHistory = tpsHistory.clone();
            snap.tpsHistoryCount = tpsHistoryCount;
        }

        new InspectorSheetDialog(this, snap, new InspectorSheetDialog.Callbacks() {
            @Override
            public void onSetContextLength(int ctx) {
                if (generating.get() || engineHandle == 0L) return;
                engineExec.execute(() -> {
                    int applied = PocketNative.nativeSetContextLength(engineHandle, ctx);
                    if (applied > 0) {
                        loadedMaxCtx = applied;
                        loadedKvUsed = 0;
                        history.clear();
                        refreshEngineInfoLocked(engineHandle, loadedModelPath, loadedMmapMs);
                        ui.post(() -> {
                            renderEmptyState(true);
                            updateComposerStrip();
                        });
                    }
                });
            }

            @Override
            public void onSetThreads(int threads) {
                if (generating.get() || engineHandle == 0L) return;
                engineExec.execute(() -> {
                    int applied = PocketNative.nativeSetThreads(engineHandle, threads);
                    if (applied > 0) {
                        activeThreads = applied;
                        ui.post(() -> updateComposerStrip());
                    }
                });
            }

            @Override public void onSetTemperature(float temp) { temperature = temp; }
            @Override public void onSetMaxTokens(int maxTok) { maxTokens = maxTok; }

            @Override
            public void onSetSpeculativeBlock(int blockSize) {
                specBlockSetting = blockSize;
                if (engineHandle != 0L && !generating.get()) {
                    engineExec.execute(() -> PocketNative.nativeSetSpeculativeBlock(engineHandle, blockSize));
                }
                updateComposerStrip();
            }

            @Override public void onSetSystemPrompt(String prompt) { systemPrompt = prompt; }

            @Override
            public void onResetKv() {
                if (generating.get()) return;
                if (activeThread != null && !activeThread.turns.isEmpty()) chatStore.save(activeThread);
                activeThread = chatStore.createNew(loadedModelName);
                history.clear();
                loadedKvUsed = 0;
                if (engineHandle != 0L) engineExec.execute(() -> PocketNative.nativeReset(engineHandle));
                renderEmptyState(engineHandle != 0L);
                updateComposerStrip();
                Toast.makeText(MainActivity.this, "Context cleared (chat saved in Logs)", Toast.LENGTH_SHORT).show();
            }
        }).show();
    }

    private void startDownload(String displayName, String quantTag, String fileName, String urlStr, long expectedBytes) {
        if (expectedBytes > 0L) {
            try {
                long avail = new StatFs(getFilesDir().getAbsolutePath()).getAvailableBytes();
                long needed = expectedBytes + 256L * 1024L * 1024L;
                if (avail < needed) {
                    dlUiState.state = ModelSheetDialog.DlVisualState.INSUFFICIENT_STORAGE;
                    dlUiState.displayName = displayName;
                    dlUiState.quantTag = quantTag;
                    dlUiState.fileName = fileName;
                    dlUiState.url = urlStr;
                    dlUiState.total = expectedBytes;
                    dlUiState.errorMsg = String.format(
                        Locale.US, "needs %s · %s free",
                        TelemetryViews.formatSize(expectedBytes), TelemetryViews.formatSize(avail)
                    );
                    ui.post(() -> {
                        if (activeModelSheet != null && activeModelSheet.isShowing()) activeModelSheet.refreshDownloadCard();
                    });
                    return;
                }
            } catch (Throwable ignored) {}
        }

        File dir = new File(getFilesDir(), "models");
        dlUiState.state = ModelSheetDialog.DlVisualState.IN_PROGRESS;
        dlUiState.displayName = displayName;
        dlUiState.quantTag = quantTag;
        dlUiState.fileName = fileName;
        dlUiState.url = urlStr;
        dlUiState.downloaded = 0L;
        dlUiState.total = expectedBytes;
        dlUiState.mbPerSec = 0.0;
        dlUiState.errorMsg = "";
        dlUiState.completedFile = null;

        beginForegroundWork("Downloading " + displayName, "Starting 4-stream download…");
        ui.post(() -> {
            showMappingBanner("Downloading " + displayName + "…", 0.02f, TelemetryViews.SEAL, v -> openModelSheet(true));
            if (activeModelSheet != null && activeModelSheet.isShowing()) activeModelSheet.refreshDownloadCard();
        });
        downloadManager.start(dir, fileName, urlStr, makeDownloadListener());
    }

    private DownloadManager.Listener makeDownloadListener() {
        return new DownloadManager.Listener() {
            @Override
            public void onProgress(String fileName, long downloaded, long total, double mbPerSec, int streams, boolean paused) {
                dlUiState.state = paused ? ModelSheetDialog.DlVisualState.PAUSED : ModelSheetDialog.DlVisualState.IN_PROGRESS;
                dlUiState.downloaded = downloaded;
                dlUiState.total = total;
                dlUiState.mbPerSec = mbPerSec;
                dlUiState.streams = streams;

                float frac = total > 0 ? (float) ((double) downloaded / (double) total) : 0.1f;
                String msg = total > 0
                    ? String.format(Locale.US, "%s of %s · %.1f MB/s",
                        TelemetryViews.formatSize(downloaded), TelemetryViews.formatSize(total), mbPerSec)
                    : String.format(Locale.US, "%s · %.1f MB/s", TelemetryViews.formatSize(downloaded), mbPerSec);

                long now = System.currentTimeMillis();
                if (now - lastDlNotifMs >= 1000L) {
                    lastDlNotifMs = now;
                    updateForegroundProgress("Downloading " + dlUiState.displayName, msg, Math.round(frac * 1000f));
                }
                ui.post(() -> {
                    showMappingBanner("Downloading " + dlUiState.displayName + " · " + msg, frac, TelemetryViews.SEAL, v -> openModelSheet(true));
                    if (activeModelSheet != null && activeModelSheet.isShowing()) activeModelSheet.refreshDownloadCard();
                });
            }

            @Override
            public void onCompleted(File finalFile) {
                endForegroundWork();
                dlUiState.state = ModelSheetDialog.DlVisualState.FINISHED;
                dlUiState.completedFile = finalFile;
                dlUiState.downloaded = finalFile.length();
                dlUiState.total = finalFile.length();
                ui.post(() -> {
                    hideMappingBanner();
                    Toast.makeText(MainActivity.this, "Downloaded " + dlUiState.displayName, Toast.LENGTH_SHORT).show();
                    if (activeModelSheet != null && activeModelSheet.isShowing()) activeModelSheet.refresh();
                    String low = finalFile.getName().toLowerCase(Locale.US);
                    if (!low.startsWith("dspark") && !low.startsWith("dflash")) {
                        loadModel(finalFile.getAbsolutePath(), loadedMaxCtx, 0, null);
                    } else if (loadedModelPath != null) {
                        loadModel(loadedModelPath, loadedMaxCtx, 0, null);
                    }
                });
            }

            @Override
            public void onPaused(String fileName, long downloaded, long total) {
                endForegroundWork();
                dlUiState.state = ModelSheetDialog.DlVisualState.PAUSED;
                dlUiState.downloaded = downloaded;
                dlUiState.total = total;
                float frac = total > 0 ? (float) ((double) downloaded / (double) total) : 0f;
                ui.post(() -> {
                    showMappingBanner("Paused · " + dlUiState.displayName, frac, TelemetryViews.WARN, v -> openModelSheet(true));
                    if (activeModelSheet != null && activeModelSheet.isShowing()) activeModelSheet.refreshDownloadCard();
                });
            }

            @Override
            public void onCancelled(String fileName) {
                endForegroundWork();
                dlUiState.state = ModelSheetDialog.DlVisualState.NONE;
                ui.post(() -> {
                    hideMappingBanner();
                    if (activeModelSheet != null && activeModelSheet.isShowing()) activeModelSheet.refreshDownloadCard();
                });
            }

            @Override
            public void onError(String fileName, String message) {
                endForegroundWork();
                dlUiState.state = ModelSheetDialog.DlVisualState.FAILED;
                dlUiState.errorMsg = message != null ? message : "Transfer failed";
                ui.post(() -> {
                    showMappingBanner("Download failed · " + dlUiState.displayName, 1f, TelemetryViews.ERR, v -> openModelSheet(true));
                    if (activeModelSheet != null && activeModelSheet.isShowing()) activeModelSheet.refreshDownloadCard();
                });
            }
        };
    }

    private void showMappingBanner(String msg, float frac, int color, View.OnClickListener click) {
        mappingBanner.setVisibility(View.VISIBLE);
        mappingBannerTv.setText(msg);
        mappingBannerBar.setValue(frac, color);
        mappingBanner.setOnClickListener(click);
    }

    private void hideMappingBanner() {
        mappingBanner.setVisibility(View.GONE);
    }

    private boolean isNearBottom() {
        if (chatScroll.getChildCount() == 0) return true;
        int bottom = chatScroll.getChildAt(0).getBottom();
        int visibleBottom = chatScroll.getHeight() + chatScroll.getScrollY();
        return (bottom - visibleBottom) <= dpx(96);
    }

    private void updateJumpButtonVisibility() {
        if (jumpLatestBtn == null || chatScroll == null) return;
        boolean show = !history.isEmpty() && !isNearBottom();
        jumpLatestBtn.setVisibility(show ? View.VISIBLE : View.GONE);
    }

    private void showFlagOutputDialog(TurnViews tv, String replyText) {
        android.app.AlertDialog.Builder b = new android.app.AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert);
        b.setTitle("Report AI output");
        b.setMessage("Responses are generated locally by open-source models on your phone and may be inaccurate or inappropriate. Nothing you type leaves your device.");
        b.setPositiveButton("Hide reply", (d, w) -> {
            tv.bodyContainer.removeAllViews();
            TextView hidden = new TextView(this);
            hidden.setText("Output hidden by user.");
            hidden.setTextColor(TelemetryViews.INK3);
            hidden.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
            hidden.setTypeface(HakoFonts.mono(this));
            tv.bodyContainer.addView(hidden);
            Toast.makeText(this, "Reply hidden locally", Toast.LENGTH_SHORT).show();
        });
        b.setNeutralButton("Report issue", (d, w) -> {
            try {
                Intent i = new Intent(Intent.ACTION_VIEW, android.net.Uri.parse("https://github.com/varien199x/hako/issues/new"));
                startActivity(i);
            } catch (Throwable ignored) {
                Toast.makeText(this, "Report issues at github.com/varien199x/hako", Toast.LENGTH_LONG).show();
            }
        });
        b.setNegativeButton("Cancel", null);
        b.show();
    }

    private static String stripThinkBlock(String raw) {
        if (raw == null) return "";
        int start = raw.indexOf("<think>");
        if (start < 0) return raw.trim();
        int end = raw.indexOf("</think>", start + 7);
        String before = raw.substring(0, start).trim();
        if (end < 0) return before;
        String after = raw.substring(end + 8).trim();
        return before.isEmpty() ? after : (after.isEmpty() ? before : (before + "\n\n" + after));
    }

    private void scrollToBottom() {
        chatScroll.post(() -> {
            chatScroll.fullScroll(View.FOCUS_DOWN);
            updateJumpButtonVisibility();
        });
    }
}
