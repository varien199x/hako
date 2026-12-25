package ai.pocketrs;

import android.content.Context;
import android.graphics.Typeface;
import android.os.Build;

/**
 * Cached loader for Hako Sumi x Sigil subsetted fonts (117.4 KB uncompressed / 68.2 KB deflated):
 * - Instrument Sans Variable (`InstrumentSans-VF.ttf`, wght 400 / 500 / 600)
 * - IBM Plex Mono (`IBMPlexMono-Regular.ttf`, `IBMPlexMono-Medium.ttf`, `IBMPlexMono-Italic.ttf`)
 */
public final class HakoFonts {
    private static volatile Typeface sansReg;
    private static volatile Typeface sansMed;
    private static volatile Typeface sansSemi;
    private static volatile Typeface monoReg;
    private static volatile Typeface monoMed;
    private static volatile Typeface monoItalic;
    private static volatile boolean initialized = false;

    private HakoFonts() {}

    public static synchronized void init(Context ctx) {
        if (initialized || ctx == null) return;
        initialized = true;
        sansReg  = loadVarSans(ctx, 400, Typeface.NORMAL);
        sansMed  = loadVarSans(ctx, 500, Typeface.NORMAL);
        sansSemi = loadVarSans(ctx, 600, Typeface.BOLD);
        monoReg    = loadAsset(ctx, "fonts/IBMPlexMono-Regular.ttf", Typeface.MONOSPACE, Typeface.NORMAL);
        monoMed    = loadAsset(ctx, "fonts/IBMPlexMono-Medium.ttf",  Typeface.MONOSPACE, Typeface.BOLD);
        monoItalic = loadAsset(ctx, "fonts/IBMPlexMono-Italic.ttf",  Typeface.MONOSPACE, Typeface.ITALIC);
    }

    private static Typeface loadVarSans(Context ctx, int weight, int fallbackStyle) {
        try {
            if (Build.VERSION.SDK_INT >= 28) {
                Typeface tf = new Typeface.Builder(ctx.getAssets(), "fonts/InstrumentSans-VF.ttf")
                    .setFontVariationSettings("'wght' " + weight)
                    .build();
                if (tf != null) return tf;
            }
            return Typeface.createFromAsset(ctx.getAssets(), "fonts/InstrumentSans-VF.ttf");
        } catch (Throwable ignored) {
            return Typeface.create(Typeface.SANS_SERIF, fallbackStyle);
        }
    }

    private static Typeface loadAsset(Context ctx, String path, Typeface fallback, int style) {
        try {
            return Typeface.createFromAsset(ctx.getAssets(), path);
        } catch (Throwable ignored) {
            return Typeface.create(fallback, style);
        }
    }

    public static Typeface sans(Context ctx) {
        if (!initialized) init(ctx);
        return sansReg != null ? sansReg : Typeface.SANS_SERIF;
    }

    public static Typeface sansMedium(Context ctx) {
        if (!initialized) init(ctx);
        return sansMed != null ? sansMed : Typeface.SANS_SERIF;
    }

    public static Typeface sansSemiBold(Context ctx) {
        if (!initialized) init(ctx);
        return sansSemi != null ? sansSemi : Typeface.DEFAULT_BOLD;
    }

    public static Typeface mono(Context ctx) {
        if (!initialized) init(ctx);
        return monoReg != null ? monoReg : Typeface.MONOSPACE;
    }

    public static Typeface monoMedium(Context ctx) {
        if (!initialized) init(ctx);
        return monoMed != null ? monoMed : Typeface.create(Typeface.MONOSPACE, Typeface.BOLD);
    }

    public static Typeface monoItalic(Context ctx) {
        if (!initialized) init(ctx);
        return monoItalic != null ? monoItalic : Typeface.create(Typeface.MONOSPACE, Typeface.ITALIC);
    }
}
