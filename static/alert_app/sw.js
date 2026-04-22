// MSDAS Intrusion Alert - Service Worker
// Handles push notifications even when app is closed / screen off

const CACHE_NAME = 'msdas-alert-v1';
const ASSETS = [
  '/alert-app/',
  '/alert-app/manifest.json',
  '/alert-app/icons/icon-192.png',
  '/alert-app/sounds/sos.wav'
];

// SOS Morse vibration pattern (... --- ...)
// dot=200ms, dash=600ms, gap=200ms, letter_gap=400ms
const SOS_VIBRATION = [
  200,150, 200,150, 200,   // S ...
  400,
  600,150, 600,150, 600,   // O ---
  400,
  200,150, 200,150, 200,   // S ...
  700
];

const ALERT_VIBRATION = [300, 100, 300, 100, 300, 100, 500];

// ── Install ────────────────────────────────────────────────────────────────
self.addEventListener('install', (e) => {
  e.waitUntil(
    caches.open(CACHE_NAME).then(cache => cache.addAll(ASSETS))
  );
  self.skipWaiting();
});

// ── Activate ───────────────────────────────────────────────────────────────
self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE_NAME).map(k => caches.delete(k)))
    )
  );
  self.clients.claim();
});

// ── Fetch (offline cache) ──────────────────────────────────────────────────
self.addEventListener('fetch', (e) => {
  e.respondWith(
    caches.match(e.request).then(r => r || fetch(e.request))
  );
});

// ── Push Notification ──────────────────────────────────────────────────────
self.addEventListener('push', (e) => {
  let data = {};
  try {
    data = e.data ? e.data.json() : {};
  } catch {
    data = { title: 'INTRUSION ALERT', body: e.data ? e.data.text() : 'Threat detected!' };
  }

  const isHighAlert = data.priority === 'HIGH' || data.zone === 'RED';
  const isSOS       = data.priority === 'SOS'  || data.sos === true;

  const title = data.title || (isHighAlert ? '🚨 INTRUSION ALERT — RED ZONE' : '⚠️ SURVEILLANCE ALERT');
  const body  = data.body  || `${data.class || 'Threat'} detected | Zone: ${data.zone || 'MONITORED'} | Confidence: ${data.confidence || '—'}`;

  const options = {
    body,
    icon:  '/alert-app/icons/icon-192.png',
    badge: '/alert-app/icons/icon-192.png',
    tag:   'msdas-alert',           // replaces previous alert (no pile-up)
    renotify: true,                 // re-alert even same tag
    requireInteraction: true,       // stays until dismissed
    silent: false,
    vibrate: isSOS ? SOS_VIBRATION : ALERT_VIBRATION,
    data: {
      url:      '/alert-app/',
      payload:  data,
      priority: data.priority || 'MEDIUM',
      timestamp: Date.now()
    },
    actions: [
      { action: 'view',    title: '👁 View Dashboard' },
      { action: 'dismiss', title: '✕ Dismiss' }
    ]
  };

  e.waitUntil(
    self.registration.showNotification(title, options)
  );
});

// ── Notification Click ─────────────────────────────────────────────────────
self.addEventListener('notificationclick', (e) => {
  e.notification.close();

  if (e.action === 'dismiss') return;

  const url = e.notification.data?.url || '/alert-app/';

  e.waitUntil(
    clients.matchAll({ type: 'window', includeUncontrolled: true }).then(clientList => {
      // If app already open — focus it and send alert data
      for (const client of clientList) {
        if (client.url.includes('/alert-app') && 'focus' in client) {
          client.postMessage({ type: 'NOTIFICATION_CLICK', payload: e.notification.data?.payload });
          return client.focus();
        }
      }
      // Otherwise open fresh
      if (clients.openWindow) return clients.openWindow(url);
    })
  );
});

// ── Background Sync (poll fallback if push fails) ─────────────────────────
self.addEventListener('sync', (e) => {
  if (e.tag === 'poll-alerts') {
    e.waitUntil(pollAlerts());
  }
});

async function pollAlerts() {
  try {
    const res  = await fetch('/api/latest-alert');
    const data = await res.json();
    if (data && data.new) {
      await self.registration.showNotification('🚨 MSDAS ALERT', {
        body:    data.body || 'New threat detected',
        vibrate: ALERT_VIBRATION,
        requireInteraction: true,
        data: { url: '/alert-app/' }
      });
    }
  } catch {}
}
