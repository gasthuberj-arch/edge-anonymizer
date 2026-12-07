mod anonymize;
mod capture;
mod inference;
#[cfg(feature = "tensorrt")]
mod postproc_cuda;
mod postproc_simd;
mod rtsp;
mod telemetry;

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use crossbeam_channel::RecvTimeoutError;
use gstreamer::prelude::ObjectExt;
use tracing_subscriber::EnvFilter;

use crate::anonymize::{
    AnonymizeConfig, AnonymizedFrame, MaskMode, PostprocKind, create_postprocessor,
    process_frame_with,
};
use crate::capture::{CaptureConfig, DecoderKind, SourceKind, start_capture};
use crate::inference::{BackendKind, create_backend};
use crate::rtsp::{EncoderKind, RtspConfig, RtspPublisher};
use crate::telemetry::{RuntimeControl, TelemetryConfig, TelemetryPublisher};

#[derive(Debug, Parser)]
#[command(
    name = "edge-anonymizer",
    version,
    about = "Zero-persistence real-time video anonymizer and kinematic telemetry pipeline"
)]
struct Cli {
    /// Video input source
    #[arg(long, value_enum, default_value_t = SourceKind::Synthetic)]
    source: SourceKind,

    /// V4L2 capture device path when --source usb
    #[arg(long, default_value = "/dev/video0")]
    device: String,

    /// Capture width in pixels
    #[arg(long, default_value_t = 1920)]
    width: u32,

    /// Capture height in pixels
    #[arg(long, default_value_t = 1080)]
    height: u32,

    /// Capture framerate in FPS
    #[arg(long, default_value_t = 30)]
    fps: u32,

    /// Inference backend
    #[arg(long, value_enum, default_value_t = BackendKind::Mock)]
    backend: BackendKind,

    /// Preprocessing, mask synthesis/dilation, and RGB wipe implementation
    #[arg(long, value_enum, default_value_t = PostprocKind::Auto)]
    postproc: PostprocKind,

    /// Directory containing yolov8n-seg.onnx and yolov8n-pose.onnx
    #[arg(long, default_value = "/var/lib/edge-anonymizer/models")]
    models_dir: PathBuf,

    /// Volatile RAM directory for compiled TensorRT .engine files
    #[arg(long, default_value = "/mnt/ramdisk/trt-cache")]
    trt_cache_dir: PathBuf,

    /// Optional explicit path to libonnxruntime.so (overrides ORT_DYLIB_PATH)
    #[arg(long)]
    ort_dylib: Option<PathBuf>,

    /// MJPEG capture decoder backend for --source usb
    #[arg(long, value_enum, default_value_t = DecoderKind::Auto)]
    decoder: DecoderKind,

    /// RTSP H.264 encoder backend
    #[arg(long, value_enum, default_value_t = EncoderKind::Auto)]
    encoder: EncoderKind,

    /// Morphological dilation radius (in pixels) around detected human masks
    #[arg(long, default_value_t = 8)]
    mask_dilation_px: u32,

    /// Anonymization mask mode (`all`, `body` for face+body with arms/hands free, or `face` only)
    #[arg(long, value_enum, default_value_t = MaskMode::All)]
    mask_mode: MaskMode,

    /// Disable optional 21-point hand landmark inference
    #[arg(long, default_value_t = false)]
    no_hands: bool,

    /// Fail-closed per-frame inference budget in milliseconds
    #[arg(long, default_value_t = 33)]
    max_inference_ms: u64,

    /// Detection confidence threshold
    #[arg(long, default_value_t = 0.35)]
    conf_threshold: f32,

    /// Greedy NMS IoU threshold
    #[arg(long, default_value_t = 0.45)]
    iou_threshold: f32,

    /// MQTT broker host
    #[arg(long, default_value = "127.0.0.1")]
    mqtt_host: String,

    /// MQTT broker port
    #[arg(long, default_value_t = 1883)]
    mqtt_port: u16,

    /// MQTT telemetry topic
    #[arg(long, default_value = "robotics/telemetry/kinematics")]
    mqtt_topic: String,

    /// Disable MQTT publishing
    #[arg(long, default_value_t = false)]
    no_mqtt: bool,

    /// RTSP bind IP address
    #[arg(long, default_value = "127.0.0.1")]
    rtsp_bind: String,

    /// RTSP listening port
    #[arg(long, default_value_t = 8554)]
    rtsp_port: u16,

    /// RTSP mount path
    #[arg(long, default_value = "/anonymized")]
    rtsp_path: String,

    /// Disable RTSP server
    #[arg(long, default_value_t = false)]
    no_rtsp: bool,

    /// Fail and exit if no capture frames arrive for this many seconds (0 disables watchdog)
    #[arg(long, default_value_t = 10)]
    capture_timeout_secs: u64,

    /// Optional path to write a single anonymized audit frame (PPM P6) for offline verification
    #[arg(long)]
    audit_ppm: Option<PathBuf>,

    /// Inspect runtime environment (compiled features, GStreamer elements, ORT/models/TRT paths) and exit
    #[arg(long, default_value_t = false)]
    check_env: bool,
}

fn run_check_env(cli: &Cli) -> Result<()> {
    let mut features = Vec::new();
    if cfg!(feature = "ort-cpu") {
        features.push("ort-cpu");
    }
    if cfg!(feature = "tensorrt") {
        features.push("tensorrt");
    }
    println!(
        "features={}",
        if features.is_empty() {
            "none".to_string()
        } else {
            features.join(",")
        }
    );

    let elements = [
        "v4l2src",
        "videotestsrc",
        "jpegdec",
        "nvv4l2decoder",
        "nvvidconv",
        "x264enc",
        "nvv4l2h264enc",
        "appsink",
        "appsrc",
    ];
    let mut has_nvv4l2decoder = false;
    let mut has_nvvidconv = false;
    let mut has_nvv4l2h264enc = false;
    for name in elements {
        let present = gstreamer::ElementFactory::find(name).is_some();
        match name {
            "nvv4l2decoder" => has_nvv4l2decoder = present,
            "nvvidconv" => has_nvvidconv = present,
            "nvv4l2h264enc" => has_nvv4l2h264enc = present,
            _ => {}
        }
        let status = if present { "ok" } else { "missing" };
        println!("gst.{name}={status}");
    }

    let nvv4l2decoder_mjpeg_ok = if has_nvv4l2decoder {
        match gstreamer::ElementFactory::make("nvv4l2decoder").build() {
            Ok(elem) => elem.find_property("mjpeg").is_some(),
            Err(err) => {
                eprintln!("gst.nvv4l2decoder.instantiate_error={err}");
                false
            }
        }
    } else {
        false
    };
    println!(
        "gst.nvv4l2decoder.mjpeg={}",
        if nvv4l2decoder_mjpeg_ok {
            "ok"
        } else {
            "missing"
        }
    );

    if cfg!(feature = "tensorrt")
        && !(has_nvv4l2decoder && has_nvvidconv && has_nvv4l2h264enc && nvv4l2decoder_mjpeg_ok)
    {
        anyhow::bail!(
            "tensorrt backend requires L4T GStreamer elements (nvv4l2decoder with mjpeg \
             property, nvvidconv, nvv4l2h264enc); ensure kmod and gnugrep are in PATH and \
             L4T libraries are in LD_LIBRARY_PATH"
        );
    }

    let ort_path = cli
        .ort_dylib
        .clone()
        .or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from));
    match ort_path {
        Some(path) => println!("ort_dylib={} exists={}", path.display(), path.exists()),
        None => println!("ort_dylib=(unset)"),
    }

    for model in [
        "yolov8n-seg.onnx",
        "yolov8n-pose.onnx",
        "hand_landmarks_detector.onnx",
    ] {
        let path = cli.models_dir.join(model);
        println!("model.{model}={} exists={}", path.display(), path.exists());
    }

    for engine in [
        "yolov8n-seg-fp16.engine",
        "yolov8n-pose-fp16.engine",
        "hand-landmarks-fp16.engine",
    ] {
        let path = cli.trt_cache_dir.join(engine);
        println!("trt.{engine}={} exists={}", path.display(), path.exists());
    }

    println!("postproc.cpu_simd={}", postproc_simd::active_simd_isa());
    println!(
        "postproc.cuda={}",
        if cfg!(feature = "tensorrt") {
            "ok"
        } else {
            "unavailable"
        }
    );

    Ok(())
}

fn write_audit_ppm(path: &Path, frame: &AnonymizedFrame) -> Result<()> {
    let mut file =
        File::create(path).with_context(|| format!("Failed to create {}", path.display()))?;
    write!(file, "P6\n{} {}\n255\n", frame.width, frame.height)?;
    file.write_all(&frame.data)?;
    file.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    gstreamer::init().context("Failed to initialize GStreamer")?;

    if cli.check_env {
        return run_check_env(&cli);
    }

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_signal = Arc::clone(&shutdown);
    ctrlc::set_handler(move || {
        shutdown_signal.store(true, Ordering::SeqCst);
    })
    .context("Failed to install Ctrl-C / SIGTERM handler")?;

    let enable_hands = !cli.no_hands;
    let mut backend = create_backend(
        cli.backend,
        &cli.models_dir,
        &cli.trt_cache_dir,
        cli.ort_dylib.as_deref(),
        enable_hands,
    )?;
    let mut postproc = create_postprocessor(cli.postproc, cli.width, cli.height)?;

    let runtime_control = Arc::new(RuntimeControl::new(cli.mask_mode));
    let control_topic = format!("{}/control", cli.mqtt_topic.trim_end_matches('/'));
    let telemetry = TelemetryPublisher::start(&TelemetryConfig {
        enabled: !cli.no_mqtt,
        host: cli.mqtt_host,
        port: cli.mqtt_port,
        topic: cli.mqtt_topic,
        control_topic,
        control: Arc::clone(&runtime_control),
    })?;

    let rtsp = RtspPublisher::start(&RtspConfig {
        enabled: !cli.no_rtsp,
        bind_addr: cli.rtsp_bind,
        port: cli.rtsp_port,
        path: cli.rtsp_path,
        width: cli.width,
        height: cli.height,
        fps: cli.fps,
        encoder: cli.encoder,
    })?;

    let (capture_handle, frame_rx) = start_capture(&CaptureConfig {
        source: cli.source,
        decoder: cli.decoder,
        device: cli.device,
        width: cli.width,
        height: cli.height,
        fps: cli.fps,
    })?;

    let mut anon_cfg = AnonymizeConfig {
        mask_dilation_px: cli.mask_dilation_px,
        max_inference_ms: cli.max_inference_ms,
        conf_threshold: cli.conf_threshold,
        iou_threshold: cli.iou_threshold,
        mask_threshold: 0.50,
        mask_mode: runtime_control.mask_mode(),
        enable_hands,
    };

    let mut audit_written = false;
    let mut processed_frames: u64 = 0;
    let mut dropped_frames: u64 = 0;
    let mut last_infer_ms: u64 = 0;
    let mut last_postproc_ms: u64 = 0;
    let mut last_postproc_mode: &'static str = postproc.name();
    let mut last_total_ms: u64 = 0;
    let mut last_subjects: usize = 0;
    let mut last_masked_pixels: usize = 0;
    let mut last_report = Instant::now();
    let capture_timeout =
        (cli.capture_timeout_secs > 0).then(|| Duration::from_secs(cli.capture_timeout_secs));
    let mut last_frame_at = Instant::now();
    let mut fatal_error: Option<String> = None;

    tracing::info!(
        source = ?cli.source,
        backend = ?cli.backend,
        postproc = postproc.name(),
        simd = postproc_simd::active_simd_isa(),
        width = cli.width,
        height = cli.height,
        fps = cli.fps,
        "edge-anonymizer pipeline running"
    );

    while !shutdown.load(Ordering::Relaxed) {
        if let Some(err_msg) = capture_handle.poll_bus_failure() {
            tracing::error!(error = %err_msg, "Capture pipeline failed; exiting for restart");
            fatal_error = Some(err_msg);
            break;
        }

        match frame_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(raw_frame) => {
                last_frame_at = Instant::now();
                anon_cfg.mask_mode = runtime_control.mask_mode();
                if let Some(outcome) = process_frame_with(
                    raw_frame,
                    backend.as_mut(),
                    postproc.as_mut(),
                    &anon_cfg,
                ) {
                    if !audit_written {
                        if let Some(ref audit_path) = cli.audit_ppm {
                            write_audit_ppm(audit_path, &outcome.anonymized)?;
                            tracing::info!(
                                path = %audit_path.display(),
                                frame_id = outcome.anonymized.frame_id,
                                timestamp_ns = outcome.anonymized.timestamp_ns,
                                "Wrote single anonymized audit PPM frame"
                            );
                            audit_written = true;
                        }
                    }

                    telemetry.publish(&outcome.telemetry);
                    rtsp.push_frame(&outcome.anonymized);
                    processed_frames += 1;
                    last_infer_ms = outcome.infer_ms;
                    last_postproc_ms = outcome.postproc_ms;
                    last_postproc_mode = outcome.postproc_mode;
                    last_total_ms = outcome.total_ms;
                    last_subjects = outcome.telemetry.subject_count;
                    last_masked_pixels = outcome.masked_pixels;
                } else {
                    dropped_frames += 1;
                }

                if last_report.elapsed() >= Duration::from_secs(2) {
                    tracing::info!(
                        processed_frames,
                        dropped_frames,
                        last_infer_ms,
                        last_postproc_ms,
                        last_total_ms,
                        postproc = last_postproc_mode,
                        last_subjects,
                        last_masked_pixels,
                        "Pipeline metrics"
                    );
                    last_report = Instant::now();
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if let Some(timeout) = capture_timeout {
                    let stalled_for = last_frame_at.elapsed();
                    if stalled_for >= timeout {
                        let msg = format!(
                            "Capture pipeline stalled: no frames received for {:.1}s (threshold: {}s)",
                            stalled_for.as_secs_f64(),
                            cli.capture_timeout_secs,
                        );
                        tracing::error!("{msg}; exiting for restart");
                        fatal_error = Some(msg);
                        break;
                    }
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                let msg = "Capture channel disconnected unexpectedly".to_string();
                tracing::error!("{msg}; exiting for restart");
                fatal_error = Some(msg);
                break;
            }
        }
    }

    tracing::info!(
        processed_frames,
        dropped_frames,
        "Shutting down edge-anonymizer cleanly"
    );
    capture_handle.stop();
    drop(rtsp);
    drop(telemetry);

    if let Some(err_msg) = fatal_error {
        anyhow::bail!("{err_msg}");
    }

    Ok(())
}
