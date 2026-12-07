use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::Result;
use rumqttc::{Client, Event, MqttOptions, Packet, QoS};
use serde::Deserialize;

use crate::anonymize::{MaskMode, TelemetryFrame};

pub struct RuntimeControl {
    mask_mode: AtomicU8,
}

#[derive(Deserialize)]
struct ControlJsonPayload {
    mask_mode: String,
}

impl RuntimeControl {
    pub fn new(initial_mode: MaskMode) -> Self {
        Self {
            mask_mode: AtomicU8::new(initial_mode as u8),
        }
    }

    pub fn mask_mode(&self) -> MaskMode {
        MaskMode::from_u8(self.mask_mode.load(Ordering::Relaxed))
    }

    /// Parses strict plain text (`"all"`, `"body"`, `"face"`) or JSON
    /// (`{"mask_mode": "body"}`) control payloads.
    pub fn apply_control_payload(&self, payload: &[u8]) -> Option<MaskMode> {
        let text = std::str::from_utf8(payload).ok()?.trim();
        if text.is_empty() {
            return None;
        }

        let mode = if let Some(m) = MaskMode::parse_strict(text) {
            m
        } else {
            let parsed: ControlJsonPayload = serde_json::from_str(text).ok()?;
            MaskMode::parse_strict(&parsed.mask_mode)?
        };

        self.mask_mode.store(mode as u8, Ordering::Relaxed);
        Some(mode)
    }
}

pub struct TelemetryConfig {
    pub enabled: bool,
    pub host: String,
    pub port: u16,
    pub topic: String,
    pub control_topic: String,
    pub control: Arc<RuntimeControl>,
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
        opts.set_max_packet_size(64 * 1024, 64 * 1024);

        let (client, mut connection) = Client::new(opts, 32);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let broker_addr = format!("{}:{}", cfg.host, cfg.port);
        let client_bg = client.clone();
        let ctrl_topic = cfg.control_topic.clone();
        let control = Arc::clone(&cfg.control);

        let thread = thread::Builder::new()
            .name("mqtt-eventloop".to_string())
            .spawn(move || {
                let mut last_err = Instant::now() - Duration::from_secs(60);
                for notification in connection.iter() {
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    match notification {
                        Ok(Event::Incoming(Packet::ConnAck(_))) => {
                            if let Err(err) = client_bg.try_subscribe(&ctrl_topic, QoS::AtMostOnce) {
                                tracing::warn!(topic = %ctrl_topic, %err, "Failed to subscribe to MQTT control topic");
                            } else {
                                tracing::info!(topic = %ctrl_topic, "Subscribed to MQTT live control topic");
                            }
                        }
                        Ok(Event::Incoming(Packet::Publish(msg))) if msg.topic == ctrl_topic => {
                            if let Some(mode) = control.apply_control_payload(&msg.payload) {
                                tracing::info!(
                                    mask_mode = mode.as_str(),
                                    "Applied live MQTT control update"
                                );
                            } else {
                                tracing::warn!(
                                    topic = %msg.topic,
                                    "Ignored invalid MQTT control payload"
                                );
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            if last_err.elapsed() >= Duration::from_secs(5) {
                                tracing::warn!(broker = %broker_addr, %err, "MQTT connection loop error");
                                last_err = Instant::now();
                            }
                            thread::sleep(Duration::from_millis(250));
                        }
                    }
                }
            })?;

        tracing::info!(
            host = %cfg.host,
            port = cfg.port,
            topic = %cfg.topic,
            control_topic = %cfg.control_topic,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_control_parses_plain_and_json_payloads() {
        let ctrl = RuntimeControl::new(MaskMode::All);
        assert_eq!(ctrl.mask_mode(), MaskMode::All);

        assert_eq!(ctrl.apply_control_payload(b"face"), Some(MaskMode::Face));
        assert_eq!(ctrl.mask_mode(), MaskMode::Face);

        assert_eq!(
            ctrl.apply_control_payload(br#"{"mask_mode":"body"}"#),
            Some(MaskMode::Body)
        );
        assert_eq!(ctrl.mask_mode(), MaskMode::Body);

        assert_eq!(ctrl.apply_control_payload(b"full"), None);
        assert_eq!(ctrl.apply_control_payload(b"invalid-mode"), None);
        assert_eq!(ctrl.apply_control_payload(b"{}"), None);
        assert_eq!(ctrl.mask_mode(), MaskMode::Body);
    }
}
