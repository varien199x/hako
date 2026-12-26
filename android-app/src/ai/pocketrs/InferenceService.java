package ai.pocketrs;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Binder;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;

/**
 * Bound + started foreground service holding a PARTIAL_WAKE_LOCK and posting Hako's
 * Sumi x Sigil notification (`ic_stat_hako`, `#9DB4E0` accent, determinate progress bar)
 * while prefilling, decoding, or downloading a GGUF model.
 */
public final class InferenceService extends Service {
    public static final String CHANNEL_ID = "hako_runtime";
    public static final int NOTIF_ID = 1001;

    private final IBinder binder = new LocalBinder();
    private PowerManager.WakeLock wakeLock;
    private NotificationManager notifManager;
    private boolean foregroundActive = false;
    private int activeWorkCount = 0;
    private int smallIconResId = android.R.drawable.stat_notify_sync_noanim;

    public final class LocalBinder extends Binder {
        public InferenceService getService() {
            return InferenceService.this;
        }
    }

    @Override
    public void onCreate() {
        super.onCreate();
        int statId = getResources().getIdentifier("ic_stat_hako", "drawable", getPackageName());
        if (statId != 0) smallIconResId = statId;

        notifManager = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (notifManager != null) {
            NotificationChannel ch = new NotificationChannel(
                CHANNEL_ID,
                "Hako Local Inference & Downloads",
                NotificationManager.IMPORTANCE_LOW
            );
            ch.setDescription("Keeps CPU active while running on-device LLM inference or downloading models");
            ch.setShowBadge(false);
            notifManager.createNotificationChannel(ch);
        }
        PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
        if (pm != null) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, getPackageName() + ":inference");
            wakeLock.setReferenceCounted(false);
        }
    }

    @Override public IBinder onBind(Intent intent) { return binder; }
    @Override public int onStartCommand(Intent intent, int flags, int startId) { return START_NOT_STICKY; }

    public synchronized void beginWork(String title, String status) {
        activeWorkCount++;
        acquireWakeLock();
        promoteOrUpdateNotification(title, status, -1);
    }

    public synchronized void updateStatus(String title, String status) {
        updateProgress(title, status, -1);
    }

    /** Update notification with optional determinate progress (`0..1000`, or `-1` for none). */
    public synchronized void updateProgress(String title, String status, int progressPerMille) {
        if (!foregroundActive) return;
        if (notifManager != null) {
            try {
                notifManager.notify(NOTIF_ID, buildNotification(title, status, progressPerMille));
            } catch (Throwable ignored) {}
        }
    }

    public synchronized void endWork() {
        if (activeWorkCount > 0) activeWorkCount--;
        if (activeWorkCount == 0) {
            releaseWakeLock();
            if (foregroundActive) {
                foregroundActive = false;
                try { stopForeground(STOP_FOREGROUND_REMOVE); } catch (Throwable ignored) {}
            }
        }
    }

    private void acquireWakeLock() {
        try {
            if (wakeLock != null && !wakeLock.isHeld()) {
                wakeLock.acquire(20L * 60L * 1000L);
            }
        } catch (Throwable ignored) {}
    }

    private void releaseWakeLock() {
        try {
            if (wakeLock != null && wakeLock.isHeld()) {
                wakeLock.release();
            }
        } catch (Throwable ignored) {}
    }

    private void promoteOrUpdateNotification(String title, String status, int progressPerMille) {
        Notification n = buildNotification(title, status, progressPerMille);
        if (!foregroundActive) {
            try {
                if (Build.VERSION.SDK_INT >= 29) {
                    startForeground(NOTIF_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
                } else {
                    startForeground(NOTIF_ID, n);
                }
                foregroundActive = true;
            } catch (Throwable ignored) {
                if (notifManager != null) {
                    try { notifManager.notify(NOTIF_ID, n); } catch (Throwable ignored2) {}
                }
            }
        } else if (notifManager != null) {
            try { notifManager.notify(NOTIF_ID, n); } catch (Throwable ignored) {}
        }
    }

    private Notification buildNotification(String title, String status, int progressPerMille) {
        Intent launch = new Intent(this, MainActivity.class);
        launch.setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        int piFlags = PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE;
        PendingIntent pi = PendingIntent.getActivity(this, 0, launch, piFlags);

        Notification.Builder b = new Notification.Builder(this, CHANNEL_ID)
            .setContentTitle(title != null ? title : "Hako")
            .setContentText(status != null ? status : "Running on-device")
            .setSmallIcon(smallIconResId)
            .setColor(TelemetryViews.LIVE)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(pi);
        if (progressPerMille >= 0) {
            b.setProgress(1000, Math.min(1000, progressPerMille), false);
        }
        return b.build();
    }

    @Override
    public void onDestroy() {
        releaseWakeLock();
        super.onDestroy();
    }
}
