package ai.pocketrs;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.UUID;

/**
 * Lightweight zero-dependency local JSON chat persistence (`getFilesDir()/chats/<id>.json`).
 * Preserves multi-turn conversations across New Chat, model switches, and app restarts.
 */
public final class ChatStore {
    public static final class Turn {
        public String role;      // "user" or "assistant"
        public String content;
        public String statsLine; // nullable for user turns
        public double thinkSec;

        public Turn(String role, String content, String statsLine, double thinkSec) {
            this.role = role;
            this.content = content;
            this.statsLine = statsLine;
            this.thinkSec = thinkSec;
        }
    }

    public static final class Thread {
        public String id;
        public String title;
        public String modelName;
        public long updatedMs;
        public final List<Turn> turns = new ArrayList<>();

        public Thread(String id, String title, String modelName, long updatedMs) {
            this.id = id;
            this.title = title;
            this.modelName = modelName;
            this.updatedMs = updatedMs;
        }
    }

    public static final class ThreadSummary {
        public final String id;
        public final String title;
        public final String modelName;
        public final long updatedMs;
        public final int turnCount;

        public ThreadSummary(String id, String title, String modelName, long updatedMs, int turnCount) {
            this.id = id;
            this.title = title;
            this.modelName = modelName;
            this.updatedMs = updatedMs;
            this.turnCount = turnCount;
        }
    }

    private final File dir;

    public ChatStore(Context ctx) {
        this.dir = new File(ctx.getFilesDir(), "chats");
        if (!dir.exists()) dir.mkdirs();
    }

    public Thread createNew(String modelName) {
        String id = UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        return new Thread(id, "Untitled session", modelName != null ? modelName : "", System.currentTimeMillis());
    }

    public synchronized void save(Thread thread) {
        if (thread == null || thread.turns.isEmpty()) return;
        try {
            if (!dir.exists()) dir.mkdirs();
            if ("Untitled session".equals(thread.title) || thread.title == null || thread.title.isEmpty()) {
                for (Turn t : thread.turns) {
                    if ("user".equals(t.role) && t.content != null && !t.content.trim().isEmpty()) {
                        String clean = t.content.trim().replaceAll("\\s+", " ");
                        thread.title = clean.length() > 54 ? clean.substring(0, 54) + "…" : clean;
                        break;
                    }
                }
            }
            thread.updatedMs = System.currentTimeMillis();

            JSONObject root = new JSONObject();
            root.put("id", thread.id);
            root.put("title", thread.title);
            root.put("model_name", thread.modelName != null ? thread.modelName : "");
            root.put("updated_ms", thread.updatedMs);

            JSONArray arr = new JSONArray();
            for (Turn t : thread.turns) {
                JSONObject o = new JSONObject();
                o.put("role", t.role);
                o.put("content", t.content != null ? t.content : "");
                if (t.statsLine != null) o.put("stats", t.statsLine);
                if (t.thinkSec > 0.0) o.put("think_sec", t.thinkSec);
                arr.put(o);
            }
            root.put("turns", arr);

            File tmp = new File(dir, thread.id + ".json.tmp");
            File dst = new File(dir, thread.id + ".json");
            byte[] bytes = root.toString().getBytes(StandardCharsets.UTF_8);
            try (FileOutputStream fos = new FileOutputStream(tmp)) {
                fos.write(bytes);
                fos.getFD().sync();
            }
            if (!tmp.renameTo(dst)) {
                dst.delete();
                tmp.renameTo(dst);
            }
        } catch (Throwable ignored) {}
    }

    public synchronized Thread load(String id) {
        if (id == null || id.isEmpty()) return null;
        File f = new File(dir, id + ".json");
        if (!f.isFile()) return null;
        try {
            String raw = readAllUtf8(f);
            JSONObject root = new JSONObject(raw);
            Thread th = new Thread(
                root.optString("id", id),
                root.optString("title", "Saved session"),
                root.optString("model_name", ""),
                root.optLong("updated_ms", f.lastModified())
            );
            JSONArray arr = root.optJSONArray("turns");
            if (arr != null) {
                for (int i = 0; i < arr.length(); i++) {
                    JSONObject o = arr.optJSONObject(i);
                    if (o == null) continue;
                    th.turns.add(new Turn(
                        o.optString("role", "user"),
                        o.optString("content", ""),
                        o.has("stats") ? o.optString("stats", null) : null,
                        o.optDouble("think_sec", 0.0)
                    ));
                }
            }
            return th;
        } catch (Throwable ignored) {
            return null;
        }
    }

    public synchronized List<ThreadSummary> listSummaries() {
        List<ThreadSummary> out = new ArrayList<>();
        if (!dir.isDirectory()) return out;
        File[] files = dir.listFiles();
        if (files == null) return out;
        for (File f : files) {
            if (!f.isFile() || !f.getName().endsWith(".json")) continue;
            try {
                JSONObject root = new JSONObject(readAllUtf8(f));
                JSONArray arr = root.optJSONArray("turns");
                int cnt = arr != null ? arr.length() : 0;
                if (cnt == 0) continue;
                out.add(new ThreadSummary(
                    root.optString("id", f.getName().replace(".json", "")),
                    root.optString("title", "Saved session"),
                    root.optString("model_name", ""),
                    root.optLong("updated_ms", f.lastModified()),
                    cnt
                ));
            } catch (Throwable ignored) {}
        }
        out.sort(Comparator.comparingLong((ThreadSummary s) -> s.updatedMs).reversed());
        return out;
    }

    public synchronized boolean delete(String id) {
        if (id == null || id.isEmpty()) return false;
        File f = new File(dir, id + ".json");
        return !f.exists() || f.delete();
    }

    private static String readAllUtf8(File f) throws Exception {
        byte[] buf = new byte[(int) Math.min(f.length(), 4 * 1024 * 1024)];
        try (FileInputStream fis = new FileInputStream(f)) {
            int off = 0;
            while (off < buf.length) {
                int n = fis.read(buf, off, buf.length - off);
                if (n < 0) break;
                off += n;
            }
            return new String(buf, 0, off, StandardCharsets.UTF_8);
        }
    }
}
