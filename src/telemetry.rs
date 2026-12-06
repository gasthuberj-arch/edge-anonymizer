use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::Result;
use rumqttc::{Client, MqttOptions, QoS};

use crate::anonymize::TelemetryFrame;

pub struct TelemetryConfig {
    pub enabled: bool,
    pub host: String,
    pub port: u16,
    pub topic: String,
}

enum PublisherState {
    Disabled,
    Enabled {
        client: Client,
        topic: String,
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    },
}

pub struct TelemetryPublisher {
    state: PublisherState,
    last_warn: std::sync::Mutex<Instant>,
}

impl TelemetryPublisher {
    pub fn start(cfg: &TelemetryConfig) -> Result<Self> {
        if !cfg.enabled {
            tracing::info!("MQTT telemetry disabled (--no-mqtt)");
            return Ok(Self {
                state: PublisherState::Disabled,
                last_warn: std::sync::Mutex::new(Instant::now() - Duration::from_secs(60)),
            });
        }

        let client_id = format!("edge-anonymizer-{}", std::process::id());
        let mut opts = MqttOptions::new(client_id, &cfg.host, cfg.port);
        opts.set_keep_alive(Duration::from_secs(10));

        let (client, mut connection) = Client::new(opts, 32);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let broker_addr = format!("{}:{}", cfg.host, cfg.port);

        let thread = thread::Builder::new()
            .name("mqtt-eventloop".to_string())
            .spawn(move || {
                let mut last_err = Instant::now() - Duration::from_secs(60);
                for notification in connection.iter() {
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Err(err) = notification {
                        if last_err.elapsed() >= Duration::from_secs(5) {
                            tracing::warn!(broker = %broker_addr, %err, "MQTT connection loop error");
                            last_err = Instant::now();
                        }
                        thread::sleep(Duration::from_millis(250));
                    }
                }
            })?;

        tracing::info!(
            host = %cfg.host,
            port = cfg.port,
            topic = %cfg.topic,
            "MQTT telemetry publisher initialized"
        );

        Ok(Self {
            state: PublisherState::Enabled {
                client,
                topic: cfg.topic.clone(),
                stop,
                thread: Some(thread),
            },
            last_warn: std::sync::Mutex::new(Instant::now() - Duration::from_secs(60)),
        })
    }

    pub fn publish(&self, frame: &TelemetryFrame) {
        let PublisherState::Enabled { client, topic, .. } = &self.state else {
            return;
        };

        let Ok(payload) = serde_json::to_vec(frame) else {
            tracing::error!("Failed to serialize telemetry JSON");
            return;
        };

        if let Err(err) = client.try_publish(topic, QoS::AtMostOnce, false, payload) {
            if let Ok(mut last) = self.last_warn.lock() {
                if last.elapsed() >= Duration::from_secs(5) {
                    tracing::warn!(%err, "MQTT try_publish failed (non-blocking drop)");
                    *last = Instant::now();
                }
            }
        }
    }
}

impl Drop for TelemetryPublisher {
    fn drop(&mut self) {
        if let PublisherState::Enabled {
            client,
            stop,
            thread,
            ..
        } = &mut self.state
        {
            stop.store(true, Ordering::Relaxed);
            let _ = client.disconnect();
            if let Some(handle) = thread.take() {
                let _ = handle.join();
            }
        }
    }
}
