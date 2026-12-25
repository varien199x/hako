package ai.pocketrs;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Properties;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicLongArray;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.atomic.AtomicReferenceArray;

/**
 * 4-stream HTTP Range resumable GGUF downloader with Pause/Resume/Cancel,
 * strict HTTP 206 + Content-Range + byte-completeness verification,
 * live MB/s throughput tracking, and GGUF magic + size integrity verification.
 */
public final class DownloadManager {
    private static final int NUM_STREAMS = 4;
    private static final long MULTISTREAM_THRESHOLD = 4L * 1024L * 1024L;

    public interface Listener {
        void onProgress(String fileName, long downloaded, long total, double mbPerSec, int streams, boolean paused);
        void onCompleted(File finalFile);
        void onPaused(String fileName, long downloaded, long total);
        void onCancelled(String fileName);
        void onError(String fileName, String message);
    }

    private static final class RangeNotSupportedException extends IOException {
        RangeNotSupportedException(String msg) { super(msg); }
    }

    private final AtomicBoolean active = new AtomicBoolean(false);
    private final AtomicBoolean pauseReq = new AtomicBoolean(false);
    private final AtomicBoolean cancelReq = new AtomicBoolean(false);
    private final ExecutorService coordinator = Executors.newSingleThreadExecutor();
    private final AtomicReferenceArray<HttpURLConnection> activeConns =
        new AtomicReferenceArray<>(NUM_STREAMS);

    private volatile String currentFileName;
    private volatile String currentUrl;
    private volatile File currentDir;
    private volatile long currentDownloaded;
    private volatile long currentTotal;

    public boolean isActive() {
        return active.get();
    }

    public boolean isPaused() {
        return !active.get() && pauseReq.get() && currentFileName != null;
    }

    public String getCurrentFileName() {
        return currentFileName;
    }

    public long getCurrentDownloaded() {
        return currentDownloaded;
    }

    public long getCurrentTotal() {
        return currentTotal;
    }

    public void pause() {
        pauseReq.set(true);
        abortActiveConnections();
    }

    public void cancel() {
        cancelReq.set(true);
        pauseReq.set(false);
        abortActiveConnections();
        if (!active.get() && currentDir != null && currentFileName != null) {
            cleanupTemp(currentDir, currentFileName);
            currentFileName = null;
            currentUrl = null;
        }
    }

    private void abortActiveConnections() {
        for (int i = 0; i < NUM_STREAMS; i++) {
            HttpURLConnection c = activeConns.getAndSet(i, null);
            if (c != null) {
                try { c.disconnect(); } catch (Throwable ignored) {}
            }
        }
    }

    public void resume(Listener listener) {
        if (currentDir != null && currentFileName != null && currentUrl != null) {
            start(currentDir, currentFileName, currentUrl, listener);
        }
    }

    public void start(File destDir, String fileName, String urlStr, Listener listener) {
        if (!active.compareAndSet(false, true)) {
            return;
        }
        pauseReq.set(false);
        cancelReq.set(false);
        currentDir = destDir;
        currentFileName = fileName;
        currentUrl = urlStr;

        coordinator.execute(() -> {
            destDir.mkdirs();
            File finalFile = new File(destDir, fileName);
            File partFile = new File(destDir, fileName + ".part");
            File metaFile = new File(destDir, fileName + ".part.meta");

            try {
                // 1. Resolve redirects and probe Content-Length + Accept-Ranges
                ProbeResult probe = probeUrl(urlStr);
                long total = probe.contentLength;
                currentTotal = total;

                if (probe.acceptRanges && total >= MULTISTREAM_THRESHOLD) {
                    try {
                        downloadMultiStream(probe.finalUrl, total, partFile, metaFile, fileName, listener);
                    } catch (RangeNotSupportedException fallback) {
                        // Server advertised Range on HEAD but ignored Range (returned 200) on GET:
                        // discard pre-allocated multi-stream part and fall back cleanly to single-stream!
                        if (!pauseReq.get() && !cancelReq.get()) {
                            cleanupTemp(destDir, fileName);
                            downloadSingleStream(probe.finalUrl, total, partFile, fileName, listener);
                        }
                    }
                } else {
                    downloadSingleStream(probe.finalUrl, total, partFile, fileName, listener);
                }

                if (cancelReq.get()) {
                    cleanupTemp(destDir, fileName);
                    currentFileName = null;
                    active.set(false);
                    listener.onCancelled(fileName);
                    return;
                }
                if (pauseReq.get()) {
                    active.set(false);
                    listener.onPaused(fileName, currentDownloaded, currentTotal);
                    return;
                }

                // 2. Integrity verification: exact byte-length check + GGUF v2/v3 magic header check
                verifyGgufIntegrity(partFile, currentTotal);
                if (finalFile.exists()) {
                    finalFile.delete();
                }
                if (!partFile.renameTo(finalFile)) {
                    throw new IOException("Failed to finalize " + finalFile.getName());
                }
                metaFile.delete();
                new File(destDir, fileName + ".part.meta.tmp").delete();
                currentFileName = null;
                active.set(false);
                listener.onCompleted(finalFile);
            } catch (Throwable t) {
                active.set(false);
                if (cancelReq.get()) {
                    cleanupTemp(destDir, fileName);
                    currentFileName = null;
                    listener.onCancelled(fileName);
                } else if (pauseReq.get()) {
                    listener.onPaused(fileName, currentDownloaded, currentTotal);
                } else {
                    listener.onError(fileName, t.getMessage() != null ? t.getMessage() : t.toString());
                }
            } finally {
                abortActiveConnections();
            }
        });
    }

    private void cleanupTemp(File dir, String fileName) {
        try { new File(dir, fileName + ".part").delete(); } catch (Throwable ignored) {}
        try { new File(dir, fileName + ".part.meta").delete(); } catch (Throwable ignored) {}
        try { new File(dir, fileName + ".part.meta.tmp").delete(); } catch (Throwable ignored) {}
    }

    private static final class ProbeResult {
        final String finalUrl;
        final long contentLength;
        final boolean acceptRanges;

        ProbeResult(String finalUrl, long contentLength, boolean acceptRanges) {
            this.finalUrl = finalUrl;
            this.contentLength = contentLength;
            this.acceptRanges = acceptRanges;
        }
    }

    private ProbeResult probeUrl(String urlStr) throws IOException {
        String current = urlStr;
        for (int hops = 0; hops < 8; hops++) {
            HttpURLConnection conn = (HttpURLConnection) new URL(current).openConnection();
            conn.setRequestMethod("HEAD");
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(15000);
            conn.setReadTimeout(20000);
            conn.setRequestProperty("User-Agent", "Hako/0.3");
            int code = conn.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null || loc.isEmpty()) break;
                current = new URL(new URL(current), loc).toString();
                continue;
            }
            long len = conn.getContentLengthLong();
            String ar = conn.getHeaderField("Accept-Ranges");
            boolean supportsRange = ar != null && ar.toLowerCase().contains("bytes");
            conn.disconnect();
            if (code >= 200 && code < 300) {
                if (!supportsRange && len >= MULTISTREAM_THRESHOLD) {
                    supportsRange = probeRangeSupport(current);
                }
                return new ProbeResult(current, len, supportsRange);
            }
            if (code == 405 || code == 403) {
                return new ProbeResult(current, -1L, false);
            }
            throw new IOException("HTTP " + code + " probing " + current);
        }
        return new ProbeResult(current, -1L, false);
    }

    private boolean probeRangeSupport(String urlStr) {
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL(urlStr).openConnection();
            conn.setConnectTimeout(10000);
            conn.setReadTimeout(10000);
            conn.setRequestProperty("User-Agent", "Hako/0.3");
            conn.setRequestProperty("Range", "bytes=0-0");
            int code = conn.getResponseCode();
            return code == 206;
        } catch (Throwable ignored) {
            return false;
        } finally {
            if (conn != null) conn.disconnect();
        }
    }

    private void downloadMultiStream(
        String urlStr,
        long total,
        File partFile,
        File metaFile,
        String fileName,
        Listener listener
    ) throws Exception {
        final long[] starts = new long[NUM_STREAMS];
        final long[] ends = new long[NUM_STREAMS];
        final AtomicLongArray cursors = new AtomicLongArray(NUM_STREAMS);
        long chunk = total / NUM_STREAMS;
        for (int i = 0; i < NUM_STREAMS; i++) {
            starts[i] = i * chunk;
            ends[i] = (i == NUM_STREAMS - 1) ? (total - 1) : ((i + 1) * chunk - 1);
            cursors.set(i, starts[i]);
        }

        // Load saved resume state if matching total length
        if (partFile.exists() && metaFile.exists() && partFile.length() == total) {
            Properties props = new Properties();
            try (FileInputStream fis = new FileInputStream(metaFile)) {
                props.load(fis);
                long savedTotal = Long.parseLong(props.getProperty("total", "-1"));
                if (savedTotal == total) {
                    for (int i = 0; i < NUM_STREAMS; i++) {
                        long c = Long.parseLong(props.getProperty("c" + i, String.valueOf(starts[i])));
                        if (c >= starts[i] && c <= ends[i] + 1) {
                            cursors.set(i, c);
                        }
                    }
                }
            } catch (Throwable ignored) {}
        } else {
            try (RandomAccessFile raf = new RandomAccessFile(partFile, "rw")) {
                raf.setLength(total);
            }
            saveMeta(metaFile, total, cursors);
        }

        long initialDone = 0L;
        for (int i = 0; i < NUM_STREAMS; i++) {
            initialDone += (cursors.get(i) - starts[i]);
        }
        final AtomicLong totalDone = new AtomicLong(initialDone);
        currentDownloaded = initialDone;
        final long startTimeNs = System.nanoTime();
        final long baseBytes = initialDone;
        final Object metaLock = new Object();
        final long[] lastUiMs = new long[] { 0L };
        final long[] lastMetaMs = new long[] { 0L };

        ExecutorService pool = Executors.newFixedThreadPool(NUM_STREAMS);
        Future<?>[] futures = new Future<?>[NUM_STREAMS];
        final AtomicReference<Throwable> workerErr = new AtomicReference<>(null);

        for (int idx = 0; idx < NUM_STREAMS; idx++) {
            final int sid = idx;
            futures[idx] = pool.submit(() -> {
                long cur = cursors.get(sid);
                if (cur > ends[sid]) return;
                HttpURLConnection conn = null;
                try (RandomAccessFile raf = new RandomAccessFile(partFile, "rw")) {
                    raf.seek(cur);
                    conn = openRangeConnection(urlStr, cur, ends[sid]);
                    activeConns.set(sid, conn);
                    int code = conn.getResponseCode();
                    if (code == 200) {
                        throw new RangeNotSupportedException(
                            "Stream " + sid + " received HTTP 200 instead of 206 Partial Content"
                        );
                    }
                    if (code != 206) {
                        throw new IOException("Stream " + sid + " expected HTTP 206, got HTTP " + code);
                    }
                    String cr = conn.getHeaderField("Content-Range");
                    if (cr != null && !cr.startsWith("bytes " + cur + "-")) {
                        throw new RangeNotSupportedException(
                            "Stream " + sid + " mismatched Content-Range: " + cr + " (expected start " + cur + ")"
                        );
                    }
                    try (InputStream in = new BufferedInputStream(conn.getInputStream(), 65536)) {
                        byte[] buf = new byte[65536];
                        int n;
                        while (!pauseReq.get() && !cancelReq.get() && workerErr.get() == null
                            && (n = in.read(buf)) != -1) {
                            long remain = (ends[sid] + 1) - cur;
                            int toWrite = (int) Math.min(n, remain);
                            if (toWrite <= 0) break;
                            raf.write(buf, 0, toWrite);
                            cur += toWrite;
                            cursors.set(sid, cur);
                            long done = totalDone.addAndGet(toWrite);
                            currentDownloaded = done;

                            long now = System.currentTimeMillis();
                            synchronized (metaLock) {
                                if (now - lastMetaMs[0] >= 1200) {
                                    lastMetaMs[0] = now;
                                    saveMeta(metaFile, total, cursors);
                                }
                                if (now - lastUiMs[0] >= 200) {
                                    lastUiMs[0] = now;
                                    double sec = Math.max(0.05, (System.nanoTime() - startTimeNs) / 1e9);
                                    double mbps = ((done - baseBytes) / 1048576.0) / sec;
                                    listener.onProgress(fileName, done, total, mbps, NUM_STREAMS, false);
                                }
                            }
                            if (cur > ends[sid]) break;
                        }
                    }
                    // Strict completeness check: catch premature EOF / truncated HTTP 206 stream!
                    if (!pauseReq.get() && !cancelReq.get() && workerErr.get() == null && cur <= ends[sid]) {
                        long got = cur - starts[sid];
                        long exp = ends[sid] - starts[sid] + 1;
                        throw new IOException(
                            "Stream " + sid + " truncated early (" + got + "/" + exp + " bytes)"
                        );
                    }
                } catch (Throwable t) {
                    if (!pauseReq.get() && !cancelReq.get()) {
                        workerErr.compareAndSet(null, t);
                        abortActiveConnections();
                    }
                } finally {
                    activeConns.compareAndSet(sid, conn, null);
                    if (conn != null) {
                        try { conn.disconnect(); } catch (Throwable ignored) {}
                    }
                }
            });
        }

        for (Future<?> f : futures) {
            try { f.get(); } catch (Throwable ignored) {}
        }
        pool.shutdownNow();
        saveMeta(metaFile, total, cursors);

        Throwable err = workerErr.get();
        if (err != null) {
            if (err instanceof Exception) {
                throw (Exception) err;
            }
            throw new IOException(err);
        }

        // Global verification that all 4 byte ranges completed with zero gaps
        if (!pauseReq.get() && !cancelReq.get()) {
            long sumDone = 0L;
            for (int i = 0; i < NUM_STREAMS; i++) {
                long c = cursors.get(i);
                if (c != ends[i] + 1) {
                    throw new IOException(
                        "Incomplete chunk " + i + ": ended at " + c + ", expected " + (ends[i] + 1)
                    );
                }
                sumDone += (c - starts[i]);
            }
            if (sumDone != total || totalDone.get() != total) {
                throw new IOException(
                    "Incomplete multi-stream download: " + sumDone + "/" + total + " bytes"
                );
            }
        }
    }

    private void downloadSingleStream(
        String urlStr,
        long knownTotal,
        File partFile,
        String fileName,
        Listener listener
    ) throws IOException {
        long existing = partFile.exists() ? partFile.length() : 0L;
        HttpURLConnection conn = openRangeConnection(urlStr, existing > 0 ? existing : -1L, -1L);
        activeConns.set(0, conn);
        try {
            int code = conn.getResponseCode();
            if (code < 200 || code >= 300) {
                throw new IOException("HTTP " + code + " downloading " + fileName);
            }
            boolean append = (code == 206 && existing > 0);
            long contentLen = conn.getContentLengthLong();
            long total = append
                ? (contentLen > 0 ? existing + contentLen : knownTotal)
                : (contentLen > 0 ? contentLen : knownTotal);
            long done = append ? existing : 0L;
            currentTotal = total;
            currentDownloaded = done;
            long startNs = System.nanoTime();
            long baseBytes = done;
            long lastUi = 0L;

            try (InputStream in = new BufferedInputStream(conn.getInputStream(), 65536);
                 FileOutputStream out = new FileOutputStream(partFile, append)) {
                byte[] buf = new byte[65536];
                int n;
                while (!pauseReq.get() && !cancelReq.get() && (n = in.read(buf)) != -1) {
                    out.write(buf, 0, n);
                    done += n;
                    currentDownloaded = done;
                    long now = System.currentTimeMillis();
                    if (now - lastUi >= 200) {
                        lastUi = now;
                        double sec = Math.max(0.05, (System.nanoTime() - startNs) / 1e9);
                        double mbps = ((done - baseBytes) / 1048576.0) / sec;
                        listener.onProgress(fileName, done, total, mbps, 1, false);
                    }
                }
            }
            if (!pauseReq.get() && !cancelReq.get() && total > 0 && done != total) {
                throw new IOException("Single-stream download truncated (" + done + "/" + total + " bytes)");
            }
        } finally {
            activeConns.compareAndSet(0, conn, null);
            try { conn.disconnect(); } catch (Throwable ignored) {}
        }
    }

    private HttpURLConnection openRangeConnection(String urlStr, long start, long end) throws IOException {
        String current = urlStr;
        for (int hops = 0; hops < 8; hops++) {
            HttpURLConnection conn = (HttpURLConnection) new URL(current).openConnection();
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(15000);
            conn.setReadTimeout(30000);
            conn.setRequestProperty("User-Agent", "Hako/0.3");
            if (start >= 0 && end >= start) {
                conn.setRequestProperty("Range", "bytes=" + start + "-" + end);
            } else if (start > 0) {
                conn.setRequestProperty("Range", "bytes=" + start + "-");
            }
            int code = conn.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null || loc.isEmpty()) return conn;
                current = new URL(new URL(current), loc).toString();
                continue;
            }
            return conn;
        }
        throw new IOException("Too many redirects for " + urlStr);
    }

    private void saveMeta(File metaFile, long total, AtomicLongArray cursors) {
        Properties p = new Properties();
        p.setProperty("total", String.valueOf(total));
        for (int i = 0; i < cursors.length(); i++) {
            p.setProperty("c" + i, String.valueOf(cursors.get(i)));
        }
        File tmp = new File(metaFile.getParentFile(), metaFile.getName() + ".tmp");
        try (FileOutputStream fos = new FileOutputStream(tmp)) {
            p.store(fos, "Hako multi-stream download state");
            fos.getFD().sync();
        } catch (Throwable ignored) {
            return;
        }
        if (metaFile.exists()) {
            metaFile.delete();
        }
        tmp.renameTo(metaFile);
    }

    /** Verify exact file size (when known) and GGUF v2/v3 header magic (`GGUF`). */
    private void verifyGgufIntegrity(File file, long expectedBytes) throws IOException {
        if (!file.exists() || file.length() < 24) {
            throw new IOException("Downloaded file is empty or truncated (< 24 bytes)");
        }
        if (expectedBytes > 0 && file.length() != expectedBytes) {
            throw new IOException(
                "Size mismatch: got " + file.length() + " bytes, expected " + expectedBytes + " bytes"
            );
        }
        byte[] hdr = new byte[8];
        try (FileInputStream fis = new FileInputStream(file)) {
            int n = fis.read(hdr);
            if (n < 8) {
                throw new IOException("Failed to read GGUF header");
            }
        }
        if (hdr[0] != 'G' || hdr[1] != 'G' || hdr[2] != 'U' || hdr[3] != 'F') {
            throw new IOException("Invalid GGUF magic header (file may be an HTML error page or corrupted)");
        }
        int ver = ByteBuffer.wrap(hdr, 4, 4).order(ByteOrder.LITTLE_ENDIAN).getInt();
        if (ver != 2 && ver != 3) {
            throw new IOException("Unsupported GGUF version " + ver);
        }
    }

    public void shutdown() {
        cancel();
        coordinator.shutdownNow();
    }
}
