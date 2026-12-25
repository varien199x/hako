package ai.pocketrs;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.ColorFilter;
import android.graphics.DashPathEffect;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.StateListDrawable;
import android.util.TypedValue;
import android.view.View;

import java.util.Locale;

/**
 * Hako · Sumi x Sigil pure Android View/Canvas design engine (zero Compose, zero Material3):
 * - Exact tokens.json palette (#070708 bg, #0D0D0F sheet, #151517 well, #F2503F seal, #9DB4E0 live)
 * - CutRectDrawable: 45-degree chamfered top-left & bottom-right corners (no corner radii)
 * - SparkMarkView: exact vermilion Spark vector path (28dp top-bar mark)
 * - SigilDividerView: exact symmetric Cybersigil hairline divider (412x28, extends edge-to-edge)
 * - SigilSpineView: exact Cybersigil spine watermark (200x260) for welcome & empty screens
 * - DiamondView, CutSwitchView (46x26 cut-6), MeterBarView (square 1-2dp), SparklineView (live #9DB4E0)
 */
public final class TelemetryViews {
    // Exact Sumi x Sigil color tokens from tokens.json
    public static final int BG              = 0xFF070708;
    public static final int SHEET           = 0xFF0D0D0F;
    public static final int WELL            = 0xFF151517;
    public static final int LINE            = 0xFF2A2B31;
    public static final int INK             = 0xFFE8E6E1;
    public static final int INK2            = 0xFFB3B5BB;
    public static final int INK3            = 0xFF8B909B;
    public static final int SEAL            = 0xFFF2503F;
    public static final int SEAL_PRESSED    = 0xFFC93F31;
    public static final int ON_SEAL         = 0xFF070708;
    public static final int LIVE            = 0xFF9DB4E0;
    public static final int WARN            = 0xFFD9A441;
    public static final int WARN_BG         = 0xFF241D0E;
    public static final int ERR             = 0xFFF08A76;
    public static final int ERR_BG          = 0xFF2A1310;
    public static final int DISABLED        = 0xFF5A5D66;
    public static final int STOP_PRESSED    = 0xFF3A3B42;
    public static final int SEGMENT_PRESSED = 0xFF1F2024;
    public static final int WHITE           = 0xFFFFFFFF;

    // Cut sizes in dp (tokens.json)
    public static final float CUT_TAG       = 5f;
    public static final float CUT_CHIP      = 6f;
    public static final float CUT_SEGMENT   = 7f;
    public static final float CUT_BUTTON    = 8f;
    public static final float CUT_CARD      = 10f;
    public static final float CUT_DIALOG    = 14f;
    public static final float CUT_EDGE      = 16f;

    private TelemetryViews() {}

    public static float dp(Context ctx, float v) {
        return TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, ctx.getResources().getDisplayMetrics());
    }

    public static int dpx(Context ctx, float v) {
        return Math.round(dp(ctx, v));
    }

    public static float fontScale(Context ctx) {
        return ctx.getResources().getConfiguration().fontScale;
    }

    /** Binary units per tokens.json: GiB for models & RAM, MB for drafters & KV cache. */
    public static String formatGiB(long bytes) {
        double gib = bytes / (1024.0 * 1024.0 * 1024.0);
        return String.format(Locale.US, "%.2f GiB", gib);
    }

    public static String formatSize(long bytes) {
        if (bytes >= 1024L * 1024L * 1024L) {
            return formatGiB(bytes);
        }
        return String.format(Locale.US, "%.0f MB", bytes / (1024.0 * 1024.0));
    }

    /** Build a 45-degree top-left & bottom-right chamfered polygon path. */
    public static void buildCutPath(Path out, float l, float t, float r, float b, float cut) {
        float c = Math.max(0f, Math.min(cut, Math.min(r - l, b - t) * 0.45f));
        out.reset();
        out.moveTo(l + c, t);
        out.lineTo(r, t);
        out.lineTo(r, b - c);
        out.lineTo(r - c, b);
        out.lineTo(l, b);
        out.lineTo(l, t + c);
        out.close();
    }

    /**
     * Exact Sumi x Sigil chamfered rectangle drawable (45-degree top-left & bottom-right cuts).
     */
    public static final class CutRectDrawable extends Drawable {
        private final float cutPx;
        private final Paint fillPaint;
        private final Paint strokePaint;
        private final float strokeWidth;
        private final Path path = new Path();

        public CutRectDrawable(Context ctx, float cutDp, int fillColor, int strokeColor, float strokeDp, boolean dashed) {
            this.cutPx = dp(ctx, cutDp);
            if (fillColor != 0) {
                fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
                fillPaint.setStyle(Paint.Style.FILL);
                fillPaint.setColor(fillColor);
            } else {
                fillPaint = null;
            }
            if (strokeColor != 0 && strokeDp > 0f) {
                strokeWidth = Math.max(1f, dp(ctx, strokeDp));
                strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
                strokePaint.setStyle(Paint.Style.STROKE);
                strokePaint.setStrokeWidth(strokeWidth);
                strokePaint.setColor(strokeColor);
                if (dashed) {
                    float d = dp(ctx, 4f);
                    strokePaint.setPathEffect(new DashPathEffect(new float[] { d, d }, 0f));
                }
            } else {
                strokeWidth = 0f;
                strokePaint = null;
            }
        }

        @Override
        public void draw(Canvas canvas) {
            Rect b = getBounds();
            if (b.width() <= 0 || b.height() <= 0) return;
            float half = strokeWidth * 0.5f;
            buildCutPath(path, b.left + half, b.top + half, b.right - half, b.bottom - half, cutPx);
            if (fillPaint != null) canvas.drawPath(path, fillPaint);
            if (strokePaint != null) canvas.drawPath(path, strokePaint);
        }

        @Override public void setAlpha(int alpha) {
            if (fillPaint != null) fillPaint.setAlpha(alpha);
            if (strokePaint != null) strokePaint.setAlpha(alpha);
        }
        @Override public void setColorFilter(ColorFilter cf) {
            if (fillPaint != null) fillPaint.setColorFilter(cf);
            if (strokePaint != null) strokePaint.setColorFilter(cf);
        }
        @Override public int getOpacity() { return PixelFormat.TRANSLUCENT; }
    }

    public static CutRectDrawable cut(Context ctx, float cutDp, int fillColor, int strokeColor) {
        return new CutRectDrawable(ctx, cutDp, fillColor, strokeColor, strokeColor != 0 ? 1f : 0f, false);
    }

    /** Interactive chamfered surface with exact pressed, focused (2dp live), and disabled states. */
    public static StateListDrawable interactiveCut(
        Context ctx,
        float cutDp,
        int normalFill,
        int pressedFill,
        int normalStroke,
        int disabledFill
    ) {
        StateListDrawable sld = new StateListDrawable();
        sld.addState(
            new int[] { -android.R.attr.state_enabled },
            new CutRectDrawable(ctx, cutDp, disabledFill, normalStroke != 0 ? LINE : 0, normalStroke != 0 ? 1f : 0f, false)
        );
        sld.addState(
            new int[] { android.R.attr.state_pressed },
            new CutRectDrawable(ctx, cutDp, pressedFill, normalStroke, normalStroke != 0 ? 1f : 0f, false)
        );
        sld.addState(
            new int[] { android.R.attr.state_focused },
            new CutRectDrawable(ctx, cutDp, normalFill, LIVE, 2f, false)
        );
        sld.addState(
            new int[] {},
            new CutRectDrawable(ctx, cutDp, normalFill, normalStroke, normalStroke != 0 ? 1f : 0f, false)
        );
        return sld;
    }

    public static StateListDrawable sealButton(Context ctx, float cutDp) {
        return interactiveCut(ctx, cutDp, SEAL, SEAL_PRESSED, 0, WELL);
    }

    public static StateListDrawable outlineButton(Context ctx, float cutDp, int strokeColor) {
        return interactiveCut(ctx, cutDp, 0, WELL, strokeColor, 0);
    }

    /** Exact vermilion Spark mark from tokens.json (`mark.star` + `mark.hooks`). */
    public static final class SparkMarkView extends View {
        private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint hookPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path starPath = new Path();
        private final Path hooksPath = new Path();

        public SparkMarkView(Context ctx) {
            super(ctx);
            fillPaint.setStyle(Paint.Style.FILL);
            fillPaint.setColor(SEAL);

            hookPaint.setStyle(Paint.Style.STROKE);
            hookPaint.setColor(SEAL);
            hookPaint.setStrokeCap(Paint.Cap.ROUND);
            hookPaint.setStrokeJoin(Paint.Join.ROUND);
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float s = Math.min(getWidth(), getHeight()) / 100f;
            if (s <= 0f) return;
            float ox = (getWidth() - 100f * s) * 0.5f;
            float oy = (getHeight() - 100f * s) * 0.5f;

            canvas.save();
            canvas.translate(ox, oy);
            canvas.scale(s, s);

            // M50 4 C52 34 62 46 92 50 C62 54 52 66 50 96 C48 66 38 54 8 50 C38 46 48 34 50 4 Z
            starPath.reset();
            starPath.moveTo(50f, 4f);
            starPath.cubicTo(52f, 34f, 62f, 46f, 92f, 50f);
            starPath.cubicTo(62f, 54f, 52f, 66f, 50f, 96f);
            starPath.cubicTo(48f, 66f, 38f, 54f, 8f, 50f);
            starPath.cubicTo(38f, 46f, 48f, 34f, 50f, 4f);
            starPath.close();
            canvas.drawPath(starPath, fillPaint);

            // 4 hooks: stroke 7 units in 100x100 viewBox
            hookPaint.setStrokeWidth(7f);
            hooksPath.reset();
            hooksPath.moveTo(34f, 34f); hooksPath.cubicTo(26f, 32f, 20f, 26f, 18f, 16f); hooksPath.cubicTo(24f, 24f, 30f, 28f, 36f, 30f);
            hooksPath.moveTo(66f, 34f); hooksPath.cubicTo(74f, 32f, 80f, 26f, 82f, 16f); hooksPath.cubicTo(76f, 24f, 70f, 28f, 64f, 30f);
            hooksPath.moveTo(34f, 66f); hooksPath.cubicTo(26f, 68f, 20f, 74f, 18f, 84f); hooksPath.cubicTo(24f, 76f, 30f, 72f, 36f, 70f);
            hooksPath.moveTo(66f, 66f); hooksPath.cubicTo(74f, 68f, 80f, 74f, 82f, 84f); hooksPath.cubicTo(76f, 76f, 70f, 72f, 64f, 70f);
            canvas.drawPath(hooksPath, hookPaint);

            canvas.restore();
        }
    }

    /**
     * Exact Cybersigil hairline divider (28dp tall, centered 412x28 sigil + edge-to-edge 1dp hairlines).
     */
    public static final class SigilDividerView extends View {
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path halfPath = new Path();

        public SigilDividerView(Context ctx) {
            super(ctx);
            paint.setStyle(Paint.Style.STROKE);
            paint.setColor(INK2);
            paint.setStrokeWidth(Math.max(1f, dp(ctx, 1f)));
            paint.setStrokeJoin(Paint.Join.MITER);
            paint.setStrokeMiter(6f);
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float w = getWidth();
            float h = getHeight();
            if (w <= 0 || h <= 0) return;

            float scale = h / 28f;
            float cx = w * 0.5f;
            float midY = 14f * scale;
            float wingEdge = 56f * scale; // 206 - 150 = 56 units from center
            float sideMargin = dp(getContext(), 16f);

            // Edge-to-edge hairlines connecting to the central sigil (150..262 in 412 viewBox)
            if (cx - wingEdge > sideMargin) {
                canvas.drawLine(sideMargin, midY, cx - wingEdge, midY, paint);
                canvas.drawLine(cx + wingEdge, midY, w - sideMargin, midY, paint);
            }

            // Draw left half then mirrored right half of central sigil
            for (int dir : new int[] { 1, -1 }) {
                canvas.save();
                canvas.translate(cx, 0f);
                canvas.scale(dir * scale, scale);
                halfPath.reset();
                // Translated so x=206 -> 0 (center):
                // M0 1 C-1 8 -7 13 -18 13 C-30 13 -38 9 -46 3 C-43 10 -46 14 -56 14
                halfPath.moveTo(0f, 1f);
                halfPath.cubicTo(-1f, 8f, -7f, 13f, -18f, 13f);
                halfPath.cubicTo(-30f, 13f, -38f, 9f, -46f, 3f);
                halfPath.cubicTo(-43f, 10f, -46f, 14f, -56f, 14f);
                // M-56 14 C-46 14 -40 18 -36 26 C-32 19 -24 15 -14 15 C-7 15 -2 19 0 27
                halfPath.cubicTo(-46f, 14f, -40f, 18f, -36f, 26f);
                halfPath.cubicTo(-32f, 19f, -24f, 15f, -14f, 15f);
                halfPath.cubicTo(-7f, 15f, -2f, 19f, 0f, 27f);
                canvas.drawPath(halfPath, paint);
                canvas.restore();
            }
        }
    }

    /** Exact Cybersigil spine watermark (viewBox 0 0 200 260) shown behind empty/welcome screens. */
    public static final class SigilSpineView extends View {
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path p = new Path();

        public SigilSpineView(Context ctx) {
            super(ctx);
            paint.setStyle(Paint.Style.STROKE);
            paint.setColor(0x3BE8E6E1); // ~23% ink subtle watermark
            paint.setStrokeWidth(Math.max(1f, dp(ctx, 1f)));
            paint.setStrokeJoin(Paint.Join.MITER);
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float w = getWidth();
            float h = getHeight();
            if (w <= 0 || h <= 0) return;
            float s = Math.min(w / 200f, h / 260f);
            float cx = w * 0.5f;
            float oy = (h - 260f * s) * 0.5f;

            for (int dir : new int[] { 1, -1 }) {
                canvas.save();
                canvas.translate(cx, oy);
                canvas.scale(dir * s, s);
                p.reset();
                if (dir == 1) {
                    p.moveTo(0f, 6f);
                    p.lineTo(0f, 254f);
                }
                p.moveTo(0f, 40f);  p.cubicTo(-20f, 44f, -38f, 36f, -56f, 14f); p.cubicTo(-48f, 40f, -34f, 58f, -8f, 66f);
                p.moveTo(0f, 96f);  p.cubicTo(-30f, 100f, -60f, 88f, -86f, 56f); p.cubicTo(-74f, 96f, -48f, 122f, -6f, 128f);
                p.moveTo(0f, 160f); p.cubicTo(-24f, 166f, -44f, 160f, -64f, 140f); p.cubicTo(-54f, 170f, -36f, 190f, -4f, 196f);
                p.moveTo(0f, 254f); p.cubicTo(-4f, 236f, -14f, 224f, -30f, 216f); p.cubicTo(-14f, 218f, -4f, 212f, 0f, 200f);
                canvas.drawPath(p, paint);
                canvas.restore();
            }
        }
    }

    /** 7dp rotated status diamond (`live`, `ink2`, `warn`, `ink3`). */
    public static final class DiamondView extends View {
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path path = new Path();

        public DiamondView(Context ctx, int color) {
            super(ctx);
            paint.setStyle(Paint.Style.FILL);
            paint.setColor(color);
        }

        public void setColor(int color) {
            paint.setColor(color);
            invalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float w = getWidth();
            float h = getHeight();
            float cx = w * 0.5f;
            float cy = h * 0.5f;
            float r = Math.min(cx, cy);
            path.reset();
            path.moveTo(cx, cy - r);
            path.lineTo(cx + r, cy);
            path.lineTo(cx, cy + r);
            path.lineTo(cx - r, cy);
            path.close();
            canvas.drawPath(path, paint);
        }
    }

    /** Custom 46x26dp cut-6 Sumi x Sigil switch (knob 20x20 cut-4). */
    public static final class CutSwitchView extends View {
        public interface OnToggleListener {
            void onToggle(boolean checked);
        }

        private final Paint trackPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint knobPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path trackPath = new Path();
        private final Path knobPath = new Path();
        private boolean checked = true;
        private OnToggleListener listener;

        public CutSwitchView(Context ctx, boolean initial) {
            super(ctx);
            this.checked = initial;
            setFocusable(true);
            setClickable(true);
            setOnClickListener(v -> {
                if (!isEnabled()) return;
                checked = !checked;
                invalidate();
                if (listener != null) listener.onToggle(checked);
            });
        }

        public void setOnToggleListener(OnToggleListener l) {
            this.listener = l;
        }

        public void setChecked(boolean c) {
            this.checked = c;
            invalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float w = getWidth();
            float h = getHeight();
            if (w <= 0 || h <= 0) return;

            boolean en = isEnabled();
            trackPaint.setColor(!en ? WELL : (checked ? INK : LINE));
            knobPaint.setColor(!en ? DISABLED : (checked ? BG : INK3));

            buildCutPath(trackPath, 0f, 0f, w, h, dp(getContext(), CUT_CHIP));
            canvas.drawPath(trackPath, trackPaint);

            float pad = dp(getContext(), 3f);
            float knob = h - pad * 2f;
            float kx = checked ? (w - pad - knob) : pad;
            buildCutPath(knobPath, kx, pad, kx + knob, pad + knob, dp(getContext(), 4f));
            canvas.drawPath(knobPath, knobPaint);
        }
    }

    /** Square-end 1-2dp horizontal meter bar (`live`, `seal`, `warn`, `err`). */
    public static final class MeterBarView extends View {
        private final Paint trackPaint = new Paint();
        private final Paint fillPaint = new Paint();
        private float fraction = 0f;

        public MeterBarView(Context ctx) {
            super(ctx);
            trackPaint.setColor(LINE);
            trackPaint.setStyle(Paint.Style.FILL);
            fillPaint.setColor(LIVE);
            fillPaint.setStyle(Paint.Style.FILL);
        }

        public void setValue(float frac, int color) {
            this.fraction = Math.max(0f, Math.min(1f, frac));
            fillPaint.setColor(color);
            invalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float w = getWidth();
            float h = getHeight();
            if (w <= 0 || h <= 0) return;
            canvas.drawRect(0, 0, w, h, trackPaint);
            if (fraction > 0.002f) {
                canvas.drawRect(0, 0, Math.max(2f, w * fraction), h, fillPaint);
            }
        }
    }

    /** Live `#9DB4E0` decode tok/s sparkline over crisp `#2A2B31` reference lines. */
    public static final class SparklineView extends View {
        private static final int CAP = 64;
        private final float[] samples = new float[CAP];
        private int count = 0;

        private final Paint gridPaint = new Paint();
        private final Paint linePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path linePath = new Path();

        public SparklineView(Context ctx) {
            super(ctx);
            gridPaint.setColor(LINE);
            gridPaint.setStrokeWidth(Math.max(1f, dp(ctx, 1f)));

            linePaint.setColor(LIVE);
            linePaint.setStyle(Paint.Style.STROKE);
            linePaint.setStrokeWidth(dp(ctx, 1.8f));
            linePaint.setStrokeCap(Paint.Cap.SQUARE);
            linePaint.setStrokeJoin(Paint.Join.MITER);
        }

        public void setSamples(float[] data, int n) {
            count = Math.min(CAP, Math.max(0, n));
            if (count > 0) {
                System.arraycopy(data, Math.max(0, n - count), samples, 0, count);
            }
            invalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float w = getWidth();
            float h = getHeight();
            if (w <= 4 || h <= 4) return;

            canvas.drawLine(0, h * 0.5f, w, h * 0.5f, gridPaint);
            canvas.drawLine(0, h - 1, w, h - 1, gridPaint);
            if (count < 2) return;

            float minV = Float.MAX_VALUE;
            float maxV = 1.0f;
            for (int i = 0; i < count; i++) {
                if (samples[i] < minV) minV = samples[i];
                if (samples[i] > maxV) maxV = samples[i];
            }
            float lo = Math.max(0f, minV * 0.85f);
            float hi = Math.max(lo + 1.0f, maxV * 1.12f);
            float pad = dp(getContext(), 4f);
            float usableH = Math.max(4f, h - pad * 2f);
            float dx = w / Math.max(1, count - 1);

            linePath.reset();
            for (int i = 0; i < count; i++) {
                float x = i * dx;
                float y = h - pad - ((samples[i] - lo) / (hi - lo)) * usableH;
                if (i == 0) linePath.moveTo(x, y);
                else linePath.lineTo(x, y);
            }
            canvas.drawPath(linePath, linePaint);
        }
    }
}
